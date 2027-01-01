#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

MlLinear ml_linear_new(int in, int out, MlRng *rng){
    MlLinear l; l.in = in; l.out = out;
    double *W = malloc((size_t)in*out*sizeof(double));
    double scale = sqrt(2.0/(in+out));
    for (int i = 0; i < in*out; i++) W[i] = ml_rng_normal(rng)*scale;
    int sw[2] = {in, out}, sb[2] = {1, out};
    l.W = ml_param(W, sw, 2); free(W);
    double *b = calloc(out, sizeof(double));
    l.b = ml_param(b, sb, 2); free(b);
    return l;
}
void ml_linear_free(MlLinear *l){ ml_param_free(l->W); ml_param_free(l->b); }
MlTensor *ml_linear_forward(MlCtx *ctx, MlLinear *l, MlTensor *x){
    MlTensor *h = ml_matmul(ctx, x, ml_use_param(ctx, l->W));
    return ml_add(ctx, h, ml_use_param(ctx, l->b));   /* bias broadcast */
}

struct MlOptim {
    MlTensor **params; int n; double lr, momentum;
    double beta1, beta2, eps; int adam, t;
    double **m, **v;   /* momentum velocity / adam moments */
};
static MlOptim *optim_new(MlTensor **params, int n, double lr){
    MlOptim *o = calloc(1, sizeof *o);
    o->params = params; o->n = n; o->lr = lr;
    o->m = malloc(n*sizeof(double*)); o->v = malloc(n*sizeof(double*));
    for (int i = 0; i < n; i++){
        o->m[i] = calloc(ml_numel(params[i]), sizeof(double));
        o->v[i] = calloc(ml_numel(params[i]), sizeof(double));
    }
    return o;
}
MlOptim *ml_sgd_new(MlTensor **params, int n, double lr, double momentum){
    MlOptim *o = optim_new(params, n, lr); o->momentum = momentum; return o;
}
MlOptim *ml_adam_new(MlTensor **params, int n, double lr,
                     double beta1, double beta2, double eps){
    MlOptim *o = optim_new(params, n, lr);
    o->adam = 1; o->beta1 = beta1; o->beta2 = beta2; o->eps = eps; return o;
}
void ml_optim_zero_grad(MlOptim *o){
    for (int i = 0; i < o->n; i++) ml_zero_grad(o->params[i]);
}
void ml_optim_step(MlOptim *o){
    o->t++;
    for (int i = 0; i < o->n; i++){
        MlTensor *p = o->params[i];
        /* access via public-ish internals: data/grad through ml_data is
           const; params created by ml_param share layout - use casts
           through accessor functions below */
        extern double *ml_param_data(MlTensor*);
        extern double *ml_param_grad(MlTensor*);
        double *data = ml_param_data(p), *grad = ml_param_grad(p);
        for (int j = 0; j < ml_numel(p); j++){
            if (o->adam){
                o->m[i][j] = o->beta1*o->m[i][j] + (1-o->beta1)*grad[j];
                o->v[i][j] = o->beta2*o->v[i][j] + (1-o->beta2)*grad[j]*grad[j];
                double mh = o->m[i][j]/(1-pow(o->beta1, o->t));
                double vh = o->v[i][j]/(1-pow(o->beta2, o->t));
                data[j] -= o->lr*mh/(sqrt(vh)+o->eps);
            } else {
                o->m[i][j] = o->momentum*o->m[i][j] - o->lr*grad[j];
                data[j] += o->m[i][j];
            }
        }
    }
}
void ml_optim_free(MlOptim *o){
    for (int i = 0; i < o->n; i++){ free(o->m[i]); free(o->v[i]); }
    free(o->m); free(o->v); free(o);
}
