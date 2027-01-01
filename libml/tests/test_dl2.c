/* Tests for DL gap category 4: RNN/LSTM/GRU, Transformer block,
 * serialization. Fixed seeds throughout; prints PASS/FAIL per check
 * and exits 1 on any failure. */
#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern double *ml_param_data(MlTensor*);
extern double *ml_param_grad(MlTensor*);

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (cond) { printf("PASS: "); printf(__VA_ARGS__); printf("\n"); } \
    else { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); failures++; } \
} while (0)

/* ---- generic weighted-sum loss for gradient checks ---- */
/* kind: 0=RNN 1=LSTM 2=GRU 3=Transformer block */
static double eval_loss(int kind, void *layer, const double *xdata,
                        const int *xshape, const double *coef,
                        int do_backward){
    MlCtx *ctx = ml_ctx_new();
    MlTensor *x = ml_tensor(ctx, xdata, xshape, 3);
    MlTensor *y = NULL;
    if (kind == 0)      y = ml_rnn_forward(ctx, layer, x, NULL);
    else if (kind == 1) y = ml_lstm_forward(ctx, layer, x, NULL);
    else if (kind == 2) y = ml_gru_forward(ctx, layer, x, NULL);
    else                y = ml_transformer_block_forward(ctx, layer, x);
    int yshape[3] = {ml_dim(y,0), ml_dim(y,1), ml_dim(y,2)};
    MlTensor *c = ml_tensor(ctx, coef, yshape, 3);
    MlTensor *loss = ml_sum(ctx, ml_mul(ctx, y, c));
    double v = ml_scalar(loss);
    if (do_backward) ml_backward(loss);
    ml_ctx_free(ctx);
    return v;
}

/* Central finite differences vs autodiff on a few elements of every
 * param. Returns max abs error; also verifies output shape. */
static double grad_check(int kind, void *layer, MlTensor **params, int n_params,
                         int B, int T, int Din, int Dout, unsigned long long seed){
    MlRng rng; ml_rng_seed(&rng, seed);
    int xshape[3] = {B, T, Din};
    double *xdata = malloc((size_t)B*T*Din*sizeof(double));
    for (int i = 0; i < B*T*Din; i++) xdata[i] = ml_rng_normal(&rng)*0.7;
    int ynumel = B*T*Dout;
    double *coef = malloc((size_t)ynumel*sizeof(double));
    for (int i = 0; i < ynumel; i++)
        coef[i] = ml_rng_normal(&rng)/sqrt((double)ynumel);

    /* shape check via one forward */
    {
        MlCtx *ctx = ml_ctx_new();
        MlTensor *x = ml_tensor(ctx, xdata, xshape, 3);
        MlTensor *y = NULL, *hl = NULL;
        if (kind == 0)      y = ml_rnn_forward(ctx, layer, x, &hl);
        else if (kind == 1) y = ml_lstm_forward(ctx, layer, x, &hl);
        else if (kind == 2) y = ml_gru_forward(ctx, layer, x, &hl);
        else                y = ml_transformer_block_forward(ctx, layer, x);
        CHECK(y && ml_dim(y,0)==B && ml_dim(y,1)==T && ml_dim(y,2)==Dout,
              "kind%d forward shape (%d,%d,%d)", kind, B, T, Dout);
        if (kind != 3){
            /* h_last must equal last time slice of y */
            double maxd = 0;
            for (int i = 0; i < B; i++)
                for (int j = 0; j < Dout; j++){
                    double d = fabs(ml_data(hl)[i*Dout+j] -
                                    ml_data(y)[(i*T+T-1)*Dout+j]);
                    if (d > maxd) maxd = d;
                }
            CHECK(hl && ml_dim(hl,0)==B && ml_dim(hl,1)==Dout && maxd == 0.0,
                  "kind%d h_last shape/equals last slice (maxdiff %.3g)", kind, maxd);
        }
        ml_ctx_free(ctx);
    }

    for (int i = 0; i < n_params; i++) ml_zero_grad(params[i]);
    eval_loss(kind, layer, xdata, xshape, coef, 1);

    double maxerr = 0;
    const double eps = 1e-6;
    for (int p = 0; p < n_params; p++){
        int n = ml_numel(params[p]);
        int idxs[4] = {0, n/3, n/2, n-1};
        for (int k = 0; k < 4; k++){
            int idx = idxs[k];
            if (k > 0 && idx == idxs[k-1]) continue;
            double analytic = ml_param_grad(params[p])[idx];
            double orig = ml_param_data(params[p])[idx];
            ml_param_data(params[p])[idx] = orig + eps;
            double lp = eval_loss(kind, layer, xdata, xshape, coef, 0);
            ml_param_data(params[p])[idx] = orig - eps;
            double lm = eval_loss(kind, layer, xdata, xshape, coef, 0);
            ml_param_data(params[p])[idx] = orig;
            double fd = (lp - lm)/(2*eps);
            double err = fabs(analytic - fd);
            if (err > maxerr) maxerr = err;
        }
    }
    free(xdata); free(coef);
    return maxerr;
}

static void test_recurrent_grads(void){
    MlRng rng; ml_rng_seed(&rng, 42);
    MlTensor *params[16];

    MlRnn rnn = ml_rnn_new(3, 5, &rng);
    int n = ml_rnn_params(&rnn, params, 16);
    double e = grad_check(0, &rnn, params, n, 2, 4, 3, 5, 1001);
    CHECK(e < 1e-6, "RNN grad vs finite diff maxerr=%.3g (<1e-6)", e);
    ml_rnn_free(&rnn);

    MlLstm lstm = ml_lstm_new(3, 5, &rng);
    n = ml_lstm_params(&lstm, params, 16);
    e = grad_check(1, &lstm, params, n, 2, 4, 3, 5, 1002);
    CHECK(e < 1e-6, "LSTM grad vs finite diff maxerr=%.3g (<1e-6)", e);
    ml_lstm_free(&lstm);

    MlGru gru = ml_gru_new(3, 5, &rng);
    n = ml_gru_params(&gru, params, 16);
    e = grad_check(2, &gru, params, n, 2, 4, 3, 5, 1003);
    CHECK(e < 1e-6, "GRU grad vs finite diff maxerr=%.3g (<1e-6)", e);
    ml_gru_free(&gru);
}

/* Delayed-memory task: x_0 = +/-1 (the symbol to remember), the
 * remaining steps are uniform noise distractors; predict the sign
 * from h_last. Only a model that carries state across T steps can
 * beat chance. */
static void gen_memory(MlRng *rng, double *X, double *y, int B, int T){
    for (int i = 0; i < B; i++){
        double s = ml_rng_uniform(rng) < 0.5 ? -1.0 : 1.0;
        X[i*T] = s;
        for (int t = 1; t < T; t++)
            X[i*T+t] = ml_rng_uniform(rng)*1.2 - 0.6;
        y[i] = s;
    }
}
static void test_lstm_memory(void){
    const int B = 32, T = 10, H = 16, epochs = 500;
    MlRng rng; ml_rng_seed(&rng, 7);
    double *X = malloc((size_t)B*T*sizeof(double));
    double *y = malloc(B*sizeof(double));
    gen_memory(&rng, X, y, B, T);

    MlLstm lstm = ml_lstm_new(1, H, &rng);
    MlLinear head = ml_linear_new(H, 1, &rng);
    MlTensor *params[8];
    int n = ml_lstm_params(&lstm, params, 8);
    params[n++] = head.W; params[n++] = head.b;
    MlOptim *opt = ml_adam_new(params, n, 0.01, 0.9, 0.999, 1e-8);

    double first_loss = 0, last_loss = 0;
    int xshape[3] = {B, T, 1}, yshape[2] = {B, 1};
    for (int ep = 0; ep < epochs; ep++){
        MlCtx *ctx = ml_ctx_new();
        MlTensor *x = ml_tensor(ctx, X, xshape, 3);
        MlTensor *hl = NULL;
        ml_lstm_forward(ctx, &lstm, x, &hl);
        MlTensor *pred = ml_linear_forward(ctx, &head, hl);
        MlTensor *tgt = ml_tensor(ctx, y, yshape, 2);
        MlTensor *loss = ml_mse_loss(ctx, pred, tgt);
        if (ep == 0) first_loss = ml_scalar(loss);
        last_loss = ml_scalar(loss);
        ml_optim_zero_grad(opt);
        ml_backward(loss);
        ml_optim_step(opt);
        ml_ctx_free(ctx);
    }
    /* fresh eval batch */
    const int BE = 128;
    double *Xe = malloc((size_t)BE*T*sizeof(double));
    double *ye = malloc(BE*sizeof(double));
    MlRng erng; ml_rng_seed(&erng, 999);
    gen_memory(&erng, Xe, ye, BE, T);
    MlCtx *ctx = ml_ctx_new();
    int eshape[3] = {BE, T, 1};
    MlTensor *x = ml_tensor(ctx, Xe, eshape, 3);
    MlTensor *hl = NULL;
    ml_lstm_forward(ctx, &lstm, x, &hl);
    MlTensor *pred = ml_linear_forward(ctx, &head, hl);
    int correct = 0; double mse = 0;
    for (int i = 0; i < BE; i++){
        double p = ml_data(pred)[i];
        if ((p > 0) == (ye[i] > 0)) correct++;
        mse += (p-ye[i])*(p-ye[i]);
    }
    mse /= BE;
    double acc = (double)correct/BE;
    printf("INFO: LSTM memory train loss %.4f -> %.4f, eval MSE %.4f acc %.3f\n",
           first_loss, last_loss, mse, acc);
    CHECK(last_loss < 0.25*first_loss,
          "LSTM memory loss dropped >4x (%.4f -> %.4f)", first_loss, last_loss);
    CHECK(acc >= 0.90, "LSTM memory eval accuracy %.3f >= 0.90", acc);
    ml_ctx_free(ctx);
    ml_optim_free(opt); ml_lstm_free(&lstm); ml_linear_free(&head);
    free(X); free(y); free(Xe); free(ye);
}

static void test_transformer(void){
    MlRng rng; ml_rng_seed(&rng, 1234);
    MlTransformerBlock blk = ml_transformer_block_new(8, 2, 16, 0.1, 555, &rng);
    blk.training = 0;                     /* deterministic for grad check */
    MlTensor *params[16];
    int n = ml_transformer_block_params(&blk, params, 16);
    CHECK(n == 16, "transformer param count %d == 16", n);
    double e = grad_check(3, &blk, params, n, 2, 3, 8, 8, 2001);
    CHECK(e < 1e-6, "Transformer grad vs finite diff maxerr=%.3g (<1e-6)", e);

    /* Simple training: regress each position onto the sequence mean
     * (broadcast over T) -- needs attention to pool across positions.
     * Fixed dataset, full-batch Adam. */
    const int N = 8, T = 4, D = 8, epochs = 300;
    MlRng drng; ml_rng_seed(&drng, 77);
    double *X = malloc((size_t)N*T*D*sizeof(double));
    double *Y = malloc((size_t)N*T*D*sizeof(double));
    for (int i = 0; i < N*T*D; i++) X[i] = ml_rng_normal(&drng);
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++){
            double m = 0;
            for (int t = 0; t < T; t++) m += X[(i*T+t)*D+d];
            m /= T;
            for (int t = 0; t < T; t++) Y[(i*T+t)*D+d] = m;
        }
    blk.training = 1; blk.drop.p = 0.0;   /* train mode, no dropout noise */
    MlOptim *opt = ml_adam_new(params, n, 0.005, 0.9, 0.999, 1e-8);
    double first_loss = 0, last_loss = 0;
    int shape[3] = {N, T, D};
    for (int ep = 0; ep < epochs; ep++){
        MlCtx *ctx = ml_ctx_new();
        MlTensor *x = ml_tensor(ctx, X, shape, 3);
        MlTensor *out = ml_transformer_block_forward(ctx, &blk, x);
        MlTensor *tgt = ml_tensor(ctx, Y, shape, 3);
        MlTensor *loss = ml_mse_loss(ctx, out, tgt);
        if (ep == 0) first_loss = ml_scalar(loss);
        last_loss = ml_scalar(loss);
        ml_optim_zero_grad(opt);
        ml_backward(loss);
        ml_optim_step(opt);
        ml_ctx_free(ctx);
    }
    printf("INFO: Transformer mean-pool train loss %.4f -> %.4f\n",
           first_loss, last_loss);
    CHECK(last_loss < 0.6*first_loss,
          "Transformer training loss dropped (%.4f -> %.4f)",
          first_loss, last_loss);
    ml_optim_free(opt);
    ml_transformer_block_free(&blk);
    free(X); free(Y);
}

static void test_serialize(void){
    const char *path = "/tmp/test_dl2_params.bin";
    MlRng rng; ml_rng_seed(&rng, 31);
    /* varied shapes incl. 1D and 3D */
    int shapes[4][3] = {{2,3,0},{1,4,0},{5,0,0},{2,2,2}};
    int ndims[4] = {2,2,1,3};
    MlTensor *params[4];
    double *orig[4];
    for (int i = 0; i < 4; i++){
        int numel = 1;
        for (int j = 0; j < ndims[i]; j++) numel *= shapes[i][j];
        double *data = malloc(numel*sizeof(double));
        for (int k = 0; k < numel; k++) data[k] = ml_rng_normal(&rng);
        params[i] = ml_param(data, shapes[i], ndims[i]);
        orig[i] = malloc(numel*sizeof(double));
        memcpy(orig[i], data, numel*sizeof(double));
        free(data);
    }
    CHECK(ml_params_save(path, params, 4) == 0, "serialize save returns 0");
    /* scramble, then load back: must be bit-identical */
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < ml_numel(params[i]); k++)
            ml_param_data(params[i])[k] = 12345.0 + k;
    CHECK(ml_params_load(path, params, 4) == 0, "serialize load returns 0");
    int identical = 1;
    for (int i = 0; i < 4; i++)
        if (memcmp(ml_data(params[i]), orig[i],
                   (size_t)ml_numel(params[i])*sizeof(double)) != 0)
            identical = 0;
    CHECK(identical, "serialize round-trip bit-identical (memcmp)");

    /* shape mismatch (same numel, transposed shape) on param 1:
     * load must return -1 and leave ALL params untouched */
    int bad_shape[2] = {4,1};
    double bad_data[4] = {9,9,9,9};
    MlTensor *bad = ml_param(bad_data, bad_shape, 2);
    MlTensor *mixed[4] = {params[0], bad, params[2], params[3]};
    double before0[6]; memcpy(before0, ml_data(params[0]), sizeof before0);
    int rc = ml_params_load(path, mixed, 4);
    CHECK(rc == -1, "serialize shape mismatch load returns -1 (got %d)", rc);
    CHECK(memcmp(ml_data(params[0]), before0, sizeof before0) == 0 &&
          memcmp(ml_data(bad), bad_data, sizeof bad_data) == 0,
          "serialize failed load left params untouched (no partial write)");
    /* wrong param count */
    CHECK(ml_params_load(path, params, 3) == -1,
          "serialize count mismatch load returns -1");
    /* missing file */
    CHECK(ml_params_load("/tmp/test_dl2_no_such_file.bin", params, 4) == -1,
          "serialize missing file load returns -1");
    ml_param_free(bad);
    for (int i = 0; i < 4; i++){ ml_param_free(params[i]); free(orig[i]); }
    remove(path);
}

int main(void){
    test_recurrent_grads();
    test_lstm_memory();
    test_transformer();
    test_serialize();
    if (failures){ printf("RESULT: %d FAILURE(S)\n", failures); return 1; }
    printf("RESULT: ALL PASS\n");
    return 0;
}
