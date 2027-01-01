#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---------- RNG ---------- */
void ml_rng_seed(MlRng *r, unsigned long long seed){
    r->s = seed ? seed : 88172645463325252ULL; r->has_spare = 0;
}
double ml_rng_uniform(MlRng *r){
    r->s ^= r->s >> 12; r->s ^= r->s << 25; r->s ^= r->s >> 27;
    unsigned long long x = r->s * 2685821657736338717ULL;
    return ((x >> 11) + 0.5) * (1.0/9007199254740992.0);
}
double ml_rng_normal(MlRng *r){
    if (r->has_spare){ r->has_spare = 0; return r->spare; }
    double u1 = ml_rng_uniform(r), u2 = ml_rng_uniform(r);
    double rad = sqrt(-2.0*log(u1)), ang = 2.0*3.141592653589793*u2;
    r->spare = rad*sin(ang); r->has_spare = 1;
    return rad*cos(ang);
}
int ml_rng_int(MlRng *r, int n){ return (int)(ml_rng_uniform(r)*n) % n; }

/* ---------- Tensor internals ---------- */
enum Op { OP_LEAF, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_SCALE, OP_MATMUL,
          OP_TRANSPOSE, OP_SUM, OP_MEAN, OP_RELU, OP_SIGMOID, OP_TANH,
          OP_SOFTMAX_CE, OP_MSE,
          /* Phase C */
          OP_RESHAPE, OP_PERMUTE, OP_BATCHED_MATMUL, OP_SOFTMAX,
          OP_CONV2D, OP_MAXPOOL, OP_AVGPOOL, OP_EMBEDDING,
          OP_LAYERNORM, OP_BATCHNORM, OP_DROPOUT, OP_ATTENTION,
          OP_ADD_CONST,
          /* Tensor gap fill: elementwise math / gather / axis reduce */
          OP_EXP, OP_LOG, OP_SQRT, OP_POW_SCALAR, OP_POW,
          OP_GATHER, OP_SCATTER_ADD, OP_SUM_AXIS, OP_MEAN_AXIS };
struct MlTensor {
    double *data, *grad;
    int shape[ML_MAX_DIMS], ndim, numel;
    int op;
    MlTensor *in[4];
    double aux;              /* scale factor / mean divisor / eps / p */
    double *aux_arr;         /* BN mean+var, dropout mask, const addend */
    int aux_int[8];          /* stride/pad/kernel/perm/causal/train/n */
    int *targets;            /* softmax CE / embedding indices */
    MlTensor *param;         /* leaf wrapping a persistent param */
    int visited;
};
struct MlCtx {
    MlTensor **items; int n, cap;
};
MlCtx *ml_ctx_new(void){
    MlCtx *c = calloc(1, sizeof *c); c->cap = 64;
    c->items = malloc(c->cap*sizeof(MlTensor*)); return c;
}
void ml_ctx_free(MlCtx *c){
    for (int i = 0; i < c->n; i++){
        free(c->items[i]->data); free(c->items[i]->grad);
        free(c->items[i]->targets); free(c->items[i]->aux_arr);
        free(c->items[i]);
    }
    free(c->items); free(c);
}
static int numel_of(const int *shape, int ndim){
    int n = 1; for (int i = 0; i < ndim; i++) n *= shape[i]; return n;
}
static MlTensor *new_tensor(MlCtx *ctx, const int *shape, int ndim){
    MlTensor *t = calloc(1, sizeof *t);
    t->ndim = ndim; memcpy(t->shape, shape, ndim*sizeof(int));
    t->numel = numel_of(shape, ndim);
    t->data = calloc(t->numel, sizeof(double));
    t->grad = calloc(t->numel, sizeof(double));
    t->op = OP_LEAF;
    if (ctx){
        if (ctx->n >= ctx->cap){ ctx->cap *= 2;
            ctx->items = realloc(ctx->items, ctx->cap*sizeof(MlTensor*)); }
        ctx->items[ctx->n++] = t;
    }
    return t;
}
MlTensor *ml_tensor(MlCtx *ctx, const double *data, const int *shape, int ndim){
    MlTensor *t = new_tensor(ctx, shape, ndim);
    if (data) memcpy(t->data, data, t->numel*sizeof(double));
    return t;
}
MlTensor *ml_param(const double *data, const int *shape, int ndim){
    return ml_tensor(NULL, data, shape, ndim);
}
void ml_param_free(MlTensor *p){ free(p->data); free(p->grad); free(p); }
void ml_zero_grad(MlTensor *p){ memset(p->grad, 0, p->numel*sizeof(double)); }
MlTensor *ml_use_param(MlCtx *ctx, MlTensor *p){
    MlTensor *t = new_tensor(ctx, p->shape, p->ndim);
    memcpy(t->data, p->data, p->numel*sizeof(double));
    t->param = p; return t;
}
const double *ml_data(const MlTensor *t){ return t->data; }
double ml_scalar(const MlTensor *t){ return t->data[0]; }
int ml_numel(const MlTensor *t){ return t->numel; }
int ml_dim(const MlTensor *t, int axis){ return t->shape[axis]; }

/* ---------- Broadcasting helpers ---------- */
static int broadcast_shape(const MlTensor *a, const MlTensor *b, int *shape){
    int nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    for (int i = 0; i < nd; i++){
        int da = i < nd - a->ndim ? 1 : a->shape[i-(nd-a->ndim)];
        int db = i < nd - b->ndim ? 1 : b->shape[i-(nd-b->ndim)];
        if (da != db && da != 1 && db != 1) return -1;
        shape[i] = da > db ? da : db;
    }
    return nd;
}
/* strides of t aligned to output ndim; 0 where broadcast */
static void aligned_strides(const MlTensor *t, int nd, int *strides){
    int offset = nd - t->ndim;
    for (int i = 0; i < nd; i++){
        if (i < offset || t->shape[i-offset] == 1){ strides[i] = 0; continue; }
        int s = 1;
        for (int j = i-offset+1; j < t->ndim; j++) s *= t->shape[j];
        strides[i] = s;
    }
}
static void unravel(int idx, const int *shape, int nd, int *coords){
    for (int i = nd-1; i >= 0; i--){ coords[i] = idx % shape[i]; idx /= shape[i]; }
}
/* Normalise a possibly-negative axis; -1 if out of range. */
static int normalize_axis(int axis, int ndim){
    if (axis < 0) axis += ndim;
    return (axis >= 0 && axis < ndim) ? axis : -1;
}
static void strides_of(const int *shape, int nd, int *strides){
    for (int i = 0; i < nd; i++){
        strides[i] = 1;
        for (int j = i+1; j < nd; j++) strides[i] *= shape[j];
    }
}
static int flat_index(const int *coords, const int *strides, int nd){
    int idx = 0;
    for (int i = 0; i < nd; i++) idx += coords[i]*strides[i];
    return idx;
}
static MlTensor *binary_op(MlCtx *ctx, MlTensor *a, MlTensor *b, int op){
    if (!ctx || !a || !b) return NULL;
    int shape[ML_MAX_DIMS] = {1,1,1,1};
    int nd = broadcast_shape(a, b, shape);
    if (nd < 0) return NULL;          /* incompatible broadcast shapes */
    MlTensor *t = new_tensor(ctx, shape, nd);
    t->op = op; t->in[0] = a; t->in[1] = b;
    int sa[ML_MAX_DIMS], sb[ML_MAX_DIMS];
    aligned_strides(a, nd, sa); aligned_strides(b, nd, sb);
    for (int i = 0; i < t->numel; i++){
        int c[ML_MAX_DIMS]; unravel(i, shape, nd, c);
        int ia = 0, ib = 0;
        for (int k = 0; k < nd; k++){ ia += c[k]*sa[k]; ib += c[k]*sb[k]; }
        double x = a->data[ia], y = b->data[ib];
        t->data[i] = op==OP_ADD ? x+y : op==OP_SUB ? x-y :
                     op==OP_MUL ? x*y : op==OP_DIV ? x/y : pow(x, y);
    }
    return t;
}
MlTensor *ml_add(MlCtx *ctx, MlTensor *a, MlTensor *b){ return binary_op(ctx,a,b,OP_ADD); }
MlTensor *ml_sub(MlCtx *ctx, MlTensor *a, MlTensor *b){ return binary_op(ctx,a,b,OP_SUB); }
MlTensor *ml_mul(MlCtx *ctx, MlTensor *a, MlTensor *b){ return binary_op(ctx,a,b,OP_MUL); }
MlTensor *ml_div(MlCtx *ctx, MlTensor *a, MlTensor *b){ return binary_op(ctx,a,b,OP_DIV); }
MlTensor *ml_scale(MlCtx *ctx, MlTensor *a, double s){
    if (!ctx || !a) return NULL;
    MlTensor *t = new_tensor(ctx, a->shape, a->ndim);
    t->op = OP_SCALE; t->in[0] = a; t->aux = s;
    for (int i = 0; i < t->numel; i++) t->data[i] = a->data[i]*s;
    return t;
}
MlTensor *ml_neg(MlCtx *ctx, MlTensor *a){ return ml_scale(ctx, a, -1.0); }

MlTensor *ml_matmul(MlCtx *ctx, MlTensor *a, MlTensor *b){
    int m = a->shape[0], k = a->shape[1], n = b->shape[1];
    int shape[2] = {m, n};
    MlTensor *t = new_tensor(ctx, shape, 2);
    t->op = OP_MATMUL; t->in[0] = a; t->in[1] = b;
    for (int i = 0; i < m; i++)
        for (int kk = 0; kk < k; kk++){
            double aik = a->data[i*k+kk];
            for (int j = 0; j < n; j++) t->data[i*n+j] += aik*b->data[kk*n+j];
        }
    return t;
}
MlTensor *ml_transpose(MlCtx *ctx, MlTensor *a){
    int shape[2] = {a->shape[1], a->shape[0]};
    MlTensor *t = new_tensor(ctx, shape, 2);
    t->op = OP_TRANSPOSE; t->in[0] = a;
    for (int i = 0; i < a->shape[0]; i++)
        for (int j = 0; j < a->shape[1]; j++)
            t->data[j*a->shape[0]+i] = a->data[i*a->shape[1]+j];
    return t;
}
static MlTensor *reduce_op(MlCtx *ctx, MlTensor *a, int op){
    if (!ctx || !a) return NULL;
    int shape[1] = {1};
    MlTensor *t = new_tensor(ctx, shape, 1);
    t->op = op; t->in[0] = a;
    double s = 0; for (int i = 0; i < a->numel; i++) s += a->data[i];
    t->data[0] = op==OP_SUM ? s : s/a->numel;
    return t;
}
MlTensor *ml_sum(MlCtx *ctx, MlTensor *a){ return reduce_op(ctx,a,OP_SUM); }
MlTensor *ml_mean(MlCtx *ctx, MlTensor *a){ return reduce_op(ctx,a,OP_MEAN); }
static MlTensor *unary_op(MlCtx *ctx, MlTensor *a, int op){
    if (!ctx || !a) return NULL;
    MlTensor *t = new_tensor(ctx, a->shape, a->ndim);
    t->op = op; t->in[0] = a;
    for (int i = 0; i < t->numel; i++){
        double x = a->data[i];
        t->data[i] = op==OP_RELU ? (x>0?x:0) :
                     op==OP_SIGMOID ? 1.0/(1.0+exp(-x)) :
                     op==OP_EXP ? exp(x) :
                     op==OP_LOG ? log(x) :
                     op==OP_SQRT ? sqrt(x) : tanh(x);
    }
    return t;
}
MlTensor *ml_relu(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_RELU); }
MlTensor *ml_sigmoid(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_SIGMOID); }
MlTensor *ml_tanh(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_TANH); }
MlTensor *ml_exp(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_EXP); }
MlTensor *ml_log(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_LOG); }
MlTensor *ml_sqrt(MlCtx *ctx, MlTensor *a){ return unary_op(ctx,a,OP_SQRT); }
MlTensor *ml_pow_scalar(MlCtx *ctx, MlTensor *a, double p){
    if (!ctx || !a) return NULL;
    MlTensor *t = new_tensor(ctx, a->shape, a->ndim);
    t->op = OP_POW_SCALAR; t->in[0] = a; t->aux = p;
    for (int i = 0; i < t->numel; i++) t->data[i] = pow(a->data[i], p);
    return t;
}
MlTensor *ml_pow(MlCtx *ctx, MlTensor *a, MlTensor *b){
    return binary_op(ctx, a, b, OP_POW);
}

/* Gather/scatter index mapping: output/update coords -> source/dest
 * flat index in a tensor with `shape`, replacing coords[axis]. */
static int mapped_index(const int *coords, const int *shape, int nd,
                        int axis, int index_along_axis){
    int strides[ML_MAX_DIMS]; strides_of(shape, nd, strides);
    int idx = 0;
    for (int i = 0; i < nd; i++)
        idx += (i == axis ? index_along_axis : coords[i]) * strides[i];
    return idx;
}
MlTensor *ml_gather(MlCtx *ctx, MlTensor *a, const int *indices, int n, int axis){
    if (!ctx || !a || !indices || n <= 0) return NULL;
    axis = normalize_axis(axis, a->ndim);
    if (axis < 0) return NULL;
    for (int i = 0; i < n; i++)
        if (indices[i] < 0 || indices[i] >= a->shape[axis]) return NULL;
    int shape[ML_MAX_DIMS];
    memcpy(shape, a->shape, a->ndim*sizeof(int));
    shape[axis] = n;
    MlTensor *t = new_tensor(ctx, shape, a->ndim);
    t->op = OP_GATHER; t->in[0] = a;
    t->aux_int[0] = axis; t->aux_int[1] = n;
    t->targets = malloc(n*sizeof(int));
    memcpy(t->targets, indices, n*sizeof(int));
    for (int i = 0; i < t->numel; i++){
        int c[ML_MAX_DIMS]; unravel(i, shape, a->ndim, c);
        t->data[i] = a->data[mapped_index(c, a->shape, a->ndim,
                                          axis, indices[c[axis]])];
    }
    return t;
}
MlTensor *ml_scatter_add(MlCtx *ctx, MlTensor *base, const int *indices,
                         MlTensor *updates, int axis){
    if (!ctx || !base || !indices || !updates) return NULL;
    if (updates->ndim != base->ndim) return NULL;
    axis = normalize_axis(axis, base->ndim);
    if (axis < 0) return NULL;
    for (int i = 0; i < base->ndim; i++)
        if (i != axis && updates->shape[i] != base->shape[i]) return NULL;
    int n = updates->shape[axis];
    if (n <= 0) return NULL;
    for (int i = 0; i < n; i++)
        if (indices[i] < 0 || indices[i] >= base->shape[axis]) return NULL;
    MlTensor *t = new_tensor(ctx, base->shape, base->ndim);
    t->op = OP_SCATTER_ADD; t->in[0] = base; t->in[1] = updates;
    t->aux_int[0] = axis; t->aux_int[1] = n;
    t->targets = malloc(n*sizeof(int));
    memcpy(t->targets, indices, n*sizeof(int));
    memcpy(t->data, base->data, base->numel*sizeof(double));
    for (int i = 0; i < updates->numel; i++){
        int c[ML_MAX_DIMS]; unravel(i, updates->shape, updates->ndim, c);
        int dst = mapped_index(c, base->shape, base->ndim,
                               axis, indices[c[axis]]);
        t->data[dst] += updates->data[i];
    }
    return t;
}
static MlTensor *reduce_axis_op(MlCtx *ctx, MlTensor *a, int axis,
                                int keepdim, int op){
    if (!ctx || !a) return NULL;
    axis = normalize_axis(axis, a->ndim);
    if (axis < 0) return NULL;
    int shape[ML_MAX_DIMS], nd;
    if (keepdim){
        nd = a->ndim;
        memcpy(shape, a->shape, nd*sizeof(int));
        shape[axis] = 1;
    } else if (a->ndim == 1){
        nd = 1; shape[0] = 1;
    } else {
        nd = a->ndim - 1;
        for (int i = 0, j = 0; i < a->ndim; i++)
            if (i != axis) shape[j++] = a->shape[i];
    }
    MlTensor *t = new_tensor(ctx, shape, nd);
    t->op = op; t->in[0] = a;
    t->aux_int[0] = axis; t->aux_int[1] = keepdim ? 1 : 0;
    int ostrides[ML_MAX_DIMS]; strides_of(shape, nd, ostrides);
    for (int i = 0; i < a->numel; i++){
        int c[ML_MAX_DIMS]; unravel(i, a->shape, a->ndim, c);
        int oc[ML_MAX_DIMS] = {0,0,0,0};
        if (keepdim){
            memcpy(oc, c, a->ndim*sizeof(int)); oc[axis] = 0;
        } else if (a->ndim > 1){
            for (int k = 0, j = 0; k < a->ndim; k++)
                if (k != axis) oc[j++] = c[k];
        }
        t->data[flat_index(oc, ostrides, nd)] += a->data[i];
    }
    if (op == OP_MEAN_AXIS)
        for (int i = 0; i < t->numel; i++) t->data[i] /= a->shape[axis];
    return t;
}
MlTensor *ml_sum_axis(MlCtx *ctx, MlTensor *a, int axis, int keepdim){
    return reduce_axis_op(ctx, a, axis, keepdim, OP_SUM_AXIS);
}
MlTensor *ml_mean_axis(MlCtx *ctx, MlTensor *a, int axis, int keepdim){
    return reduce_axis_op(ctx, a, axis, keepdim, OP_MEAN_AXIS);
}

MlTensor *ml_softmax_cross_entropy(MlCtx *ctx, MlTensor *logits, const int *targets){
    int n = logits->shape[0], c = logits->shape[1];
    int shape[1] = {1};
    MlTensor *t = new_tensor(ctx, shape, 1);
    t->op = OP_SOFTMAX_CE; t->in[0] = logits;
    t->targets = malloc(n*sizeof(int)); memcpy(t->targets, targets, n*sizeof(int));
    double loss = 0;
    for (int i = 0; i < n; i++){
        double mx = logits->data[i*c];
        for (int j = 1; j < c; j++) if (logits->data[i*c+j] > mx) mx = logits->data[i*c+j];
        double s = 0;
        for (int j = 0; j < c; j++) s += exp(logits->data[i*c+j]-mx);
        loss += mx + log(s) - logits->data[i*c+targets[i]];
    }
    t->data[0] = loss/n;
    return t;
}
MlTensor *ml_mse_loss(MlCtx *ctx, MlTensor *pred, MlTensor *target){
    int shape[1] = {1};
    MlTensor *t = new_tensor(ctx, shape, 1);
    t->op = OP_MSE; t->in[0] = pred; t->in[1] = target;
    double s = 0;
    for (int i = 0; i < pred->numel; i++){
        double d = pred->data[i]-target->data[i]; s += d*d;
    }
    t->data[0] = s/pred->numel;
    return t;
}

/* ================= Phase C ops ================= */
MlTensor *ml_reshape(MlCtx *ctx, MlTensor *a, const int *shape, int ndim){
    MlTensor *t = new_tensor(ctx, shape, ndim);
    t->op = OP_RESHAPE; t->in[0] = a;
    memcpy(t->data, a->data, a->numel*sizeof(double));
    return t;
}
MlTensor *ml_flatten(MlCtx *ctx, MlTensor *a){
    int shape[2] = {a->shape[0], a->numel/a->shape[0]};
    return ml_reshape(ctx, a, shape, 2);
}
MlTensor *ml_permute(MlCtx *ctx, MlTensor *a, const int *perm){
    int shape[ML_MAX_DIMS];
    for (int i = 0; i < a->ndim; i++) shape[i] = a->shape[perm[i]];
    MlTensor *t = new_tensor(ctx, shape, a->ndim);
    t->op = OP_PERMUTE; t->in[0] = a;
    for (int i = 0; i < a->ndim; i++) t->aux_int[i] = perm[i];
    /* strides in a */
    int stride[ML_MAX_DIMS];
    for (int i = 0; i < a->ndim; i++){
        stride[i] = 1;
        for (int j = i+1; j < a->ndim; j++) stride[i] *= a->shape[j];
    }
    for (int idx = 0; idx < t->numel; idx++){
        int c[ML_MAX_DIMS]; unravel(idx, shape, a->ndim, c);
        int src = 0;
        for (int i = 0; i < a->ndim; i++) src += c[i]*stride[perm[i]];
        t->data[idx] = a->data[src];
    }
    return t;
}
MlTensor *ml_batched_matmul(MlCtx *ctx, MlTensor *a, MlTensor *b){
    int B = a->shape[0], m = a->shape[1], k = a->shape[2], n = b->shape[2];
    int shape[3] = {B, m, n};
    MlTensor *t = new_tensor(ctx, shape, 3);
    t->op = OP_BATCHED_MATMUL; t->in[0] = a; t->in[1] = b;
    for (int bb = 0; bb < B; bb++)
        for (int i = 0; i < m; i++)
            for (int kk = 0; kk < k; kk++){
                double aik = a->data[(bb*m+i)*k+kk];
                for (int j = 0; j < n; j++)
                    t->data[(bb*m+i)*n+j] += aik*b->data[(bb*k+kk)*n+j];
            }
    return t;
}
MlTensor *ml_softmax(MlCtx *ctx, MlTensor *a){
    MlTensor *t = new_tensor(ctx, a->shape, a->ndim);
    t->op = OP_SOFTMAX; t->in[0] = a;
    int d = a->shape[a->ndim-1], rows = a->numel/d;
    for (int r = 0; r < rows; r++){
        double mx = a->data[r*d];
        for (int j = 1; j < d; j++) if (a->data[r*d+j] > mx) mx = a->data[r*d+j];
        double s = 0;
        for (int j = 0; j < d; j++){ t->data[r*d+j] = exp(a->data[r*d+j]-mx); s += t->data[r*d+j]; }
        for (int j = 0; j < d; j++) t->data[r*d+j] /= s;
    }
    return t;
}
MlTensor *ml_conv2d(MlCtx *ctx, MlTensor *x, MlTensor *w, MlTensor *bias,
                    int stride, int padding){
    int N=x->shape[0], Cin=x->shape[1], H=x->shape[2], W=x->shape[3];
    int Cout=w->shape[0], KH=w->shape[2], KW=w->shape[3];
    int OH=(H+2*padding-KH)/stride+1, OW=(W+2*padding-KW)/stride+1;
    int shape[4]={N,Cout,OH,OW};
    MlTensor *t=new_tensor(ctx,shape,4);
    t->op=OP_CONV2D; t->in[0]=x; t->in[1]=w; t->in[2]=bias;
    t->aux_int[0]=stride; t->aux_int[1]=padding;
    for(int n=0;n<N;n++) for(int co=0;co<Cout;co++)
      for(int oh=0;oh<OH;oh++) for(int ow=0;ow<OW;ow++){
        double s = bias ? bias->data[co] : 0;
        for(int ci=0;ci<Cin;ci++) for(int kh=0;kh<KH;kh++) for(int kw=0;kw<KW;kw++){
            int ih=oh*stride+kh-padding, iw=ow*stride+kw-padding;
            if(ih<0||ih>=H||iw<0||iw>=W) continue;
            s += x->data[((n*Cin+ci)*H+ih)*W+iw] *
                 w->data[((co*Cin+ci)*KH+kh)*KW+kw];
        }
        t->data[((n*Cout+co)*OH+oh)*OW+ow]=s;
      }
    return t;
}
static MlTensor *pool_op(MlCtx *ctx, MlTensor *x, int kernel, int stride, int op){
    int N=x->shape[0], C=x->shape[1], H=x->shape[2], W=x->shape[3];
    int OH=(H-kernel)/stride+1, OW=(W-kernel)/stride+1;
    int shape[4]={N,C,OH,OW};
    MlTensor *t=new_tensor(ctx,shape,4);
    t->op=op; t->in[0]=x; t->aux_int[0]=kernel; t->aux_int[1]=stride;
    for(int n=0;n<N;n++) for(int c=0;c<C;c++)
      for(int oh=0;oh<OH;oh++) for(int ow=0;ow<OW;ow++){
        double best=-1e300, sum=0;
        for(int kh=0;kh<kernel;kh++) for(int kw=0;kw<kernel;kw++){
            double v=x->data[((n*C+c)*H+oh*stride+kh)*W+ow*stride+kw];
            if(v>best)best=v; sum+=v;
        }
        t->data[((n*C+c)*OH+oh)*OW+ow] =
            op==OP_MAXPOOL ? best : sum/(kernel*kernel);
      }
    return t;
}
MlTensor *ml_maxpool2d(MlCtx *ctx, MlTensor *x, int kernel, int stride){
    return pool_op(ctx,x,kernel,stride,OP_MAXPOOL);
}
MlTensor *ml_avgpool2d(MlCtx *ctx, MlTensor *x, int kernel, int stride){
    return pool_op(ctx,x,kernel,stride,OP_AVGPOOL);
}
MlTensor *ml_embedding(MlCtx *ctx, MlTensor *weight, const int *indices, int n){
    int dim=weight->shape[1];
    int shape[2]={n,dim};
    MlTensor *t=new_tensor(ctx,shape,2);
    t->op=OP_EMBEDDING; t->in[0]=weight; t->aux_int[0]=n;
    t->targets=malloc(n*sizeof(int)); memcpy(t->targets,indices,n*sizeof(int));
    for(int i=0;i<n;i++)
        memcpy(&t->data[i*dim],&weight->data[indices[i]*dim],dim*sizeof(double));
    return t;
}
MlTensor *ml_layernorm(MlCtx *ctx, MlTensor *x, MlTensor *gamma, MlTensor *beta,
                       double eps){
    MlTensor *t=new_tensor(ctx,x->shape,x->ndim);
    t->op=OP_LAYERNORM; t->in[0]=x; t->in[1]=gamma; t->in[2]=beta; t->aux=eps;
    int d=x->shape[x->ndim-1], rows=x->numel/d;
    for(int r=0;r<rows;r++){
        double mean=0; for(int j=0;j<d;j++) mean+=x->data[r*d+j]; mean/=d;
        double var=0; for(int j=0;j<d;j++){double e=x->data[r*d+j]-mean; var+=e*e;} var/=d;
        double inv=1.0/sqrt(var+eps);
        for(int j=0;j<d;j++){
            double xhat=(x->data[r*d+j]-mean)*inv;
            double g=gamma?gamma->data[j]:1.0, b=beta?beta->data[j]:0.0;
            t->data[r*d+j]=g*xhat+b;
        }
    }
    return t;
}
MlTensor *ml_batchnorm(MlCtx *ctx, MlTensor *x, MlTensor *gamma, MlTensor *beta,
                       double *running_mean, double *running_var,
                       double momentum, double eps, int train){
    MlTensor *t=new_tensor(ctx,x->shape,x->ndim);
    t->op=OP_BATCHNORM; t->in[0]=x; t->in[1]=gamma; t->in[2]=beta;
    t->aux=eps; t->aux_int[0]=train;
    int C=x->shape[1];
    int per_channel=x->numel/C;
    int inner=1; for(int i=2;i<x->ndim;i++) inner*=x->shape[i];
    double *mean=malloc(C*sizeof(double)), *var=malloc(C*sizeof(double));
    for(int c=0;c<C;c++){
        if(train){
            double s=0;
            for(int idx=0;idx<x->numel;idx++)
                if((idx/inner)%C==c) s+=x->data[idx];
            mean[c]=s/per_channel;
            double v=0;
            for(int idx=0;idx<x->numel;idx++)
                if((idx/inner)%C==c){double e=x->data[idx]-mean[c]; v+=e*e;}
            var[c]=v/per_channel;
            if(running_mean){
                running_mean[c]=(1-momentum)*running_mean[c]+momentum*mean[c];
                double unbiased=per_channel>1?var[c]*per_channel/(per_channel-1):var[c];
                running_var[c]=(1-momentum)*running_var[c]+momentum*unbiased;
            }
        } else { mean[c]=running_mean[c]; var[c]=running_var[c]; }
    }
    t->aux_arr=malloc(2*C*sizeof(double));
    memcpy(t->aux_arr,mean,C*sizeof(double));
    memcpy(t->aux_arr+C,var,C*sizeof(double));
    for(int idx=0;idx<x->numel;idx++){
        int c=(idx/inner)%C;
        double xhat=(x->data[idx]-mean[c])/sqrt(var[c]+eps);
        double g=gamma?gamma->data[c]:1.0, b=beta?beta->data[c]:0.0;
        t->data[idx]=g*xhat+b;
    }
    free(mean); free(var);
    return t;
}
MlTensor *ml_dropout(MlCtx *ctx, MlTensor *x, double p, int train, MlRng *rng){
    MlTensor *t=new_tensor(ctx,x->shape,x->ndim);
    t->op=OP_DROPOUT; t->in[0]=x; t->aux=p; t->aux_int[0]=train;
    t->aux_arr=malloc(x->numel*sizeof(double));
    for(int i=0;i<x->numel;i++){
        double m = train ? (ml_rng_uniform(rng)>=p ? 1.0/(1.0-p) : 0.0) : 1.0;
        t->aux_arr[i]=m; t->data[i]=x->data[i]*m;
    }
    return t;
}
MlTensor *ml_attention(MlCtx *ctx, MlTensor *Q, MlTensor *K, MlTensor *V, int causal){
    int N=Q->shape[0], T=Q->shape[1], D=Q->shape[2];
    MlTensor *t=new_tensor(ctx,Q->shape,3);
    t->op=OP_ATTENTION; t->in[0]=Q; t->in[1]=K; t->in[2]=V; t->aux_int[0]=causal;
    double scale=1.0/sqrt((double)D);
    double *scores=malloc((size_t)T*T*sizeof(double));
    for(int n=0;n<N;n++){
        for(int i=0;i<T;i++){
            double mx=-1e300;
            for(int j=0;j<T;j++){
                if(causal && j>i){ scores[i*T+j]=-1e300; continue; }
                double s=0;
                for(int d=0;d<D;d++) s+=Q->data[(n*T+i)*D+d]*K->data[(n*T+j)*D+d];
                scores[i*T+j]=s*scale;
                if(scores[i*T+j]>mx)mx=scores[i*T+j];
            }
            double sum=0;
            for(int j=0;j<T;j++){
                scores[i*T+j]=exp(scores[i*T+j]-mx); sum+=scores[i*T+j];
            }
            for(int j=0;j<T;j++) scores[i*T+j]/=sum;
        }
        for(int i=0;i<T;i++) for(int d=0;d<D;d++){
            double s=0;
            for(int j=0;j<T;j++) s+=scores[i*T+j]*V->data[(n*T+j)*D+d];
            t->data[(n*T+i)*D+d]=s;
        }
    }
    free(scores);
    return t;
}
MlTensor *ml_add_positional_encoding(MlCtx *ctx, MlTensor *x){
    MlTensor *t=new_tensor(ctx,x->shape,x->ndim);
    t->op=OP_ADD_CONST; t->in[0]=x;
    int T=x->shape[1], D=x->shape[2];
    t->aux_arr=calloc(x->numel,sizeof(double));
    for(int idx=0;idx<x->numel;idx++){
        int pos=(idx/D)%T, d=idx%D;
        double angle=pos/pow(10000.0,(2*(d/2))/(double)D);
        t->aux_arr[idx]=(d%2==0)?sin(angle):cos(angle);
        t->data[idx]=x->data[idx]+t->aux_arr[idx];
    }
    return t;
}

/* ---------- Backward ---------- */
static void accum_broadcast_grad(MlTensor *in, const MlTensor *out,
                                 const double *gout_scaled){
    /* gout_scaled: gradient wrt out elements pre-multiplied by local deriv
       factor arrays handled by caller via two passes; here plain sum. */
    int nd = out->ndim;
    int s[ML_MAX_DIMS]; aligned_strides(in, nd, s);
    for (int i = 0; i < out->numel; i++){
        int c[ML_MAX_DIMS]; unravel(i, out->shape, nd, c);
        int idx = 0; for (int k = 0; k < nd; k++) idx += c[k]*s[k];
        in->grad[idx] += gout_scaled[i];
    }
}
static void backward_node(MlTensor *t){
    MlTensor *a = t->in[0], *b = t->in[1];
    switch (t->op){
    case OP_LEAF:
        if (t->param)
            for (int i = 0; i < t->numel; i++) t->param->grad[i] += t->grad[i];
        break;
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_POW: {
        int nd = t->ndim;
        int sa[ML_MAX_DIMS], sb[ML_MAX_DIMS];
        aligned_strides(a, nd, sa); aligned_strides(b, nd, sb);
        double *ga = malloc(t->numel*sizeof(double));
        double *gb = malloc(t->numel*sizeof(double));
        for (int i = 0; i < t->numel; i++){
            int c[ML_MAX_DIMS]; unravel(i, t->shape, nd, c);
            int ia = 0, ib = 0;
            for (int k = 0; k < nd; k++){ ia += c[k]*sa[k]; ib += c[k]*sb[k]; }
            double x = a->data[ia], y = b->data[ib], g = t->grad[i];
            ga[i] = t->op==OP_ADD ? g : t->op==OP_SUB ? g :
                    t->op==OP_MUL ? g*y : t->op==OP_DIV ? g/y :
                    (y==0.0 ? 0.0 : g*y*pow(x, y-1.0));
            gb[i] = t->op==OP_ADD ? g : t->op==OP_SUB ? -g :
                    t->op==OP_MUL ? g*x : t->op==OP_DIV ? -g*x/(y*y) :
                    g*pow(x, y)*log(x);
        }
        accum_broadcast_grad(a, t, ga);
        accum_broadcast_grad(b, t, gb);
        free(ga); free(gb);
        break; }
    case OP_SCALE:
        for (int i = 0; i < t->numel; i++) a->grad[i] += t->grad[i]*t->aux;
        break;
    case OP_MATMUL: {
        int m = a->shape[0], k = a->shape[1], n = b->shape[1];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++){
                double g = t->grad[i*n+j];
                for (int kk = 0; kk < k; kk++){
                    a->grad[i*k+kk] += g*b->data[kk*n+j];
                    b->grad[kk*n+j] += g*a->data[i*k+kk];
                }
            }
        break; }
    case OP_TRANSPOSE:
        for (int i = 0; i < a->shape[0]; i++)
            for (int j = 0; j < a->shape[1]; j++)
                a->grad[i*a->shape[1]+j] += t->grad[j*a->shape[0]+i];
        break;
    case OP_SUM:
        for (int i = 0; i < a->numel; i++) a->grad[i] += t->grad[0];
        break;
    case OP_MEAN:
        for (int i = 0; i < a->numel; i++) a->grad[i] += t->grad[0]/a->numel;
        break;
    case OP_RELU:
        for (int i = 0; i < t->numel; i++)
            if (a->data[i] > 0) a->grad[i] += t->grad[i];
        break;
    case OP_SIGMOID:
        for (int i = 0; i < t->numel; i++){
            double s = t->data[i]; a->grad[i] += t->grad[i]*s*(1-s);
        }
        break;
    case OP_TANH:
        for (int i = 0; i < t->numel; i++){
            double s = t->data[i]; a->grad[i] += t->grad[i]*(1-s*s);
        }
        break;
    case OP_EXP:
        for (int i = 0; i < t->numel; i++) a->grad[i] += t->grad[i]*t->data[i];
        break;
    case OP_LOG:
        for (int i = 0; i < t->numel; i++) a->grad[i] += t->grad[i]/a->data[i];
        break;
    case OP_SQRT:
        for (int i = 0; i < t->numel; i++)
            a->grad[i] += t->grad[i]*0.5/t->data[i];
        break;
    case OP_POW_SCALAR:
        if (t->aux != 0.0)
            for (int i = 0; i < t->numel; i++)
                a->grad[i] += t->grad[i]*t->aux*pow(a->data[i], t->aux-1.0);
        break;
    case OP_GATHER: {
        int axis = t->aux_int[0];
        for (int i = 0; i < t->numel; i++){
            int c[ML_MAX_DIMS]; unravel(i, t->shape, t->ndim, c);
            int src = mapped_index(c, a->shape, a->ndim,
                                   axis, t->targets[c[axis]]);
            a->grad[src] += t->grad[i];   /* scatter-add: repeats accumulate */
        }
        break; }
    case OP_SCATTER_ADD: {
        int axis = t->aux_int[0];
        for (int i = 0; i < t->numel; i++) a->grad[i] += t->grad[i];
        for (int i = 0; i < b->numel; i++){
            int c[ML_MAX_DIMS]; unravel(i, b->shape, b->ndim, c);
            int dst = mapped_index(c, a->shape, a->ndim,
                                   axis, t->targets[c[axis]]);
            b->grad[i] += t->grad[dst];   /* gather from output grad */
        }
        break; }
    case OP_SUM_AXIS: case OP_MEAN_AXIS: {
        int axis = t->aux_int[0], keepdim = t->aux_int[1];
        double scale = t->op==OP_MEAN_AXIS ? 1.0/a->shape[axis] : 1.0;
        int ostrides[ML_MAX_DIMS]; strides_of(t->shape, t->ndim, ostrides);
        for (int i = 0; i < a->numel; i++){
            int c[ML_MAX_DIMS]; unravel(i, a->shape, a->ndim, c);
            int oc[ML_MAX_DIMS] = {0,0,0,0};
            if (keepdim){
                memcpy(oc, c, a->ndim*sizeof(int)); oc[axis] = 0;
            } else if (a->ndim > 1){
                for (int k = 0, j = 0; k < a->ndim; k++)
                    if (k != axis) oc[j++] = c[k];
            }
            a->grad[i] += t->grad[flat_index(oc, ostrides, t->ndim)]*scale;
        }
        break; }
    case OP_SOFTMAX_CE: {
        int n = a->shape[0], c = a->shape[1];
        for (int i = 0; i < n; i++){
            double mx = a->data[i*c];
            for (int j = 1; j < c; j++) if (a->data[i*c+j] > mx) mx = a->data[i*c+j];
            double s = 0;
            for (int j = 0; j < c; j++) s += exp(a->data[i*c+j]-mx);
            for (int j = 0; j < c; j++){
                double p = exp(a->data[i*c+j]-mx)/s;
                a->grad[i*c+j] += t->grad[0]*(p - (j==t->targets[i] ? 1.0 : 0.0))/n;
            }
        }
        break; }
    case OP_MSE:
        for (int i = 0; i < a->numel; i++){
            double d = a->data[i]-b->data[i];
            a->grad[i] += t->grad[0]*2*d/a->numel;
            b->grad[i] -= t->grad[0]*2*d/a->numel;
        }
        break;
    case OP_RESHAPE: case OP_ADD_CONST:
        for (int i = 0; i < t->numel; i++) a->grad[i] += t->grad[i];
        break;
    case OP_PERMUTE: {
        int stride[ML_MAX_DIMS];
        for (int i = 0; i < a->ndim; i++){
            stride[i] = 1;
            for (int j = i+1; j < a->ndim; j++) stride[i] *= a->shape[j];
        }
        for (int idx = 0; idx < t->numel; idx++){
            int c[ML_MAX_DIMS]; unravel(idx, t->shape, a->ndim, c);
            int src = 0;
            for (int i = 0; i < a->ndim; i++) src += c[i]*stride[t->aux_int[i]];
            a->grad[src] += t->grad[idx];
        }
        break; }
    case OP_BATCHED_MATMUL: {
        int B=a->shape[0], m=a->shape[1], k=a->shape[2], n=b->shape[2];
        for(int bb=0;bb<B;bb++) for(int i=0;i<m;i++) for(int j=0;j<n;j++){
            double g=t->grad[(bb*m+i)*n+j];
            for(int kk=0;kk<k;kk++){
                a->grad[(bb*m+i)*k+kk]+=g*b->data[(bb*k+kk)*n+j];
                b->grad[(bb*k+kk)*n+j]+=g*a->data[(bb*m+i)*k+kk];
            }
        }
        break; }
    case OP_SOFTMAX: {
        int d=a->shape[a->ndim-1], rows=a->numel/d;
        for(int r=0;r<rows;r++){
            double dot=0;
            for(int j=0;j<d;j++) dot+=t->grad[r*d+j]*t->data[r*d+j];
            for(int j=0;j<d;j++)
                a->grad[r*d+j]+=t->data[r*d+j]*(t->grad[r*d+j]-dot);
        }
        break; }
    case OP_CONV2D: {
        MlTensor *w=b, *bias=t->in[2];
        int N=a->shape[0], Cin=a->shape[1], H=a->shape[2], W=a->shape[3];
        int Cout=w->shape[0], KH=w->shape[2], KW=w->shape[3];
        int OH=t->shape[2], OW=t->shape[3];
        int stride=t->aux_int[0], pad=t->aux_int[1];
        for(int n=0;n<N;n++) for(int co=0;co<Cout;co++)
          for(int oh=0;oh<OH;oh++) for(int ow=0;ow<OW;ow++){
            double g=t->grad[((n*Cout+co)*OH+oh)*OW+ow];
            if(bias) bias->grad[co]+=g;
            for(int ci=0;ci<Cin;ci++) for(int kh=0;kh<KH;kh++) for(int kw=0;kw<KW;kw++){
                int ih=oh*stride+kh-pad, iw=ow*stride+kw-pad;
                if(ih<0||ih>=H||iw<0||iw>=W) continue;
                a->grad[((n*Cin+ci)*H+ih)*W+iw]+=g*w->data[((co*Cin+ci)*KH+kh)*KW+kw];
                w->grad[((co*Cin+ci)*KH+kh)*KW+kw]+=g*a->data[((n*Cin+ci)*H+ih)*W+iw];
            }
          }
        break; }
    case OP_MAXPOOL: case OP_AVGPOOL: {
        int N=a->shape[0], C=a->shape[1], H=a->shape[2], W=a->shape[3];
        int OH=t->shape[2], OW=t->shape[3];
        int kernel=t->aux_int[0], stride=t->aux_int[1];
        for(int n=0;n<N;n++) for(int c=0;c<C;c++)
          for(int oh=0;oh<OH;oh++) for(int ow=0;ow<OW;ow++){
            double g=t->grad[((n*C+c)*OH+oh)*OW+ow];
            if(t->op==OP_AVGPOOL){
                for(int kh=0;kh<kernel;kh++) for(int kw=0;kw<kernel;kw++)
                    a->grad[((n*C+c)*H+oh*stride+kh)*W+ow*stride+kw]+=g/(kernel*kernel);
            } else {
                double best=-1e300; int bi=0,bj=0;
                for(int kh=0;kh<kernel;kh++) for(int kw=0;kw<kernel;kw++){
                    double v=a->data[((n*C+c)*H+oh*stride+kh)*W+ow*stride+kw];
                    if(v>best){best=v;bi=kh;bj=kw;}
                }
                a->grad[((n*C+c)*H+oh*stride+bi)*W+ow*stride+bj]+=g;
            }
          }
        break; }
    case OP_EMBEDDING: {
        int dim=a->shape[1], n=t->aux_int[0];
        for(int i=0;i<n;i++)
            for(int d=0;d<dim;d++)
                a->grad[t->targets[i]*dim+d]+=t->grad[i*dim+d];
        break; }
    case OP_LAYERNORM: {
        MlTensor *gamma=b, *beta=t->in[2];
        int d=a->shape[a->ndim-1], rows=a->numel/d;
        for(int r=0;r<rows;r++){
            double mean=0; for(int j=0;j<d;j++) mean+=a->data[r*d+j]; mean/=d;
            double var=0; for(int j=0;j<d;j++){double e=a->data[r*d+j]-mean;var+=e*e;} var/=d;
            double inv=1.0/sqrt(var+t->aux);
            double *xhat=malloc(d*sizeof(double)), *dxhat=malloc(d*sizeof(double));
            double sum_dxhat=0, sum_dxhat_xhat=0;
            for(int j=0;j<d;j++){
                xhat[j]=(a->data[r*d+j]-mean)*inv;
                double g=gamma?gamma->data[j]:1.0;
                dxhat[j]=t->grad[r*d+j]*g;
                sum_dxhat+=dxhat[j]; sum_dxhat_xhat+=dxhat[j]*xhat[j];
                if(gamma) gamma->grad[j]+=t->grad[r*d+j]*xhat[j];
                if(beta) beta->grad[j]+=t->grad[r*d+j];
            }
            for(int j=0;j<d;j++)
                a->grad[r*d+j]+=inv/d*(d*dxhat[j]-sum_dxhat-xhat[j]*sum_dxhat_xhat);
            free(xhat); free(dxhat);
        }
        break; }
    case OP_BATCHNORM: {
        MlTensor *gamma=b, *beta=t->in[2];
        int C=a->shape[1], per_channel=a->numel/C;
        int inner=1; for(int i=2;i<a->ndim;i++) inner*=a->shape[i];
        int train=t->aux_int[0];
        double *mean=t->aux_arr, *var=t->aux_arr+C;
        for(int c=0;c<C;c++){
            double inv=1.0/sqrt(var[c]+t->aux);
            double gpar=gamma?gamma->data[c]:1.0;
            double sum_dxhat=0, sum_dxhat_xhat=0;
            for(int idx=0;idx<a->numel;idx++){
                if((idx/inner)%C!=c) continue;
                double xhat=(a->data[idx]-mean[c])*inv;
                double dxhat=t->grad[idx]*gpar;
                sum_dxhat+=dxhat; sum_dxhat_xhat+=dxhat*xhat;
                if(gamma) gamma->grad[c]+=t->grad[idx]*xhat;
                if(beta) beta->grad[c]+=t->grad[idx];
            }
            for(int idx=0;idx<a->numel;idx++){
                if((idx/inner)%C!=c) continue;
                double xhat=(a->data[idx]-mean[c])*inv;
                double dxhat=t->grad[idx]*gpar;
                if(train)
                    a->grad[idx]+=inv/per_channel*(per_channel*dxhat-sum_dxhat-xhat*sum_dxhat_xhat);
                else
                    a->grad[idx]+=dxhat*inv;
            }
        }
        break; }
    case OP_DROPOUT:
        for(int i=0;i<t->numel;i++) a->grad[i]+=t->grad[i]*t->aux_arr[i];
        break;
    case OP_ATTENTION: {
        MlTensor *K=b, *V=t->in[2];
        int N=a->shape[0], T=a->shape[1], D=a->shape[2];
        int causal=t->aux_int[0];
        double scale=1.0/sqrt((double)D);
        double *P=malloc((size_t)T*T*sizeof(double));
        double *dP=malloc((size_t)T*T*sizeof(double));
        for(int n=0;n<N;n++){
            for(int i=0;i<T;i++){
                double mx=-1e300;
                for(int j=0;j<T;j++){
                    if(causal && j>i){P[i*T+j]=-1e300;continue;}
                    double s=0;
                    for(int d=0;d<D;d++) s+=a->data[(n*T+i)*D+d]*K->data[(n*T+j)*D+d];
                    P[i*T+j]=s*scale; if(P[i*T+j]>mx)mx=P[i*T+j];
                }
                double sum=0;
                for(int j=0;j<T;j++){P[i*T+j]=exp(P[i*T+j]-mx);sum+=P[i*T+j];}
                for(int j=0;j<T;j++) P[i*T+j]/=sum;
            }
            /* dV and dP */
            for(int i=0;i<T;i++) for(int j=0;j<T;j++){
                double s=0;
                for(int d=0;d<D;d++){
                    s+=t->grad[(n*T+i)*D+d]*V->data[(n*T+j)*D+d];
                    V->grad[(n*T+j)*D+d]+=P[i*T+j]*t->grad[(n*T+i)*D+d];
                }
                dP[i*T+j]=s;
            }
            /* softmax backward -> dS, then dQ/dK */
            for(int i=0;i<T;i++){
                double dot=0;
                for(int j=0;j<T;j++) dot+=dP[i*T+j]*P[i*T+j];
                for(int j=0;j<T;j++){
                    double dS=P[i*T+j]*(dP[i*T+j]-dot)*scale;
                    for(int d=0;d<D;d++){
                        a->grad[(n*T+i)*D+d]+=dS*K->data[(n*T+j)*D+d];
                        K->grad[(n*T+j)*D+d]+=dS*a->data[(n*T+i)*D+d];
                    }
                }
            }
        }
        free(P); free(dP);
        break; }
    }
}
static void topo(MlTensor *t, MlTensor ***order, int *count, int *cap){
    if (!t || t->visited) return;
    t->visited = 1;
    for (int i = 0; i < 4; i++) topo(t->in[i], order, count, cap);
    if (*count >= *cap){ *cap *= 2; *order = realloc(*order, *cap*sizeof(MlTensor*)); }
    (*order)[(*count)++] = t;
}
void ml_backward(MlTensor *loss){
    int cap = 256, count = 0;
    MlTensor **order = malloc(cap*sizeof(MlTensor*));
    topo(loss, &order, &count, &cap);
    loss->grad[0] += 1.0;
    for (int i = count-1; i >= 0; i--) backward_node(order[i]);
    free(order);
}

/* internal accessors for optimizer (same library) */
double *ml_param_data(MlTensor *p){ return p->data; }
double *ml_param_grad(MlTensor *p){ return p->grad; }
