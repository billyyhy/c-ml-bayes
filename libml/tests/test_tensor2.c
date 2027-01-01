/* test_tensor2 - exp/log/sqrt/pow, gather/scatter_add, axis reductions,
 * broadcasting edges. Gradients checked against central finite
 * differences (eps=1e-6, tolerance 1e-6) of a weighted-sum loss. */
#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

extern double *ml_param_grad(MlTensor *p);

static int checks = 0, fails = 0;
#define CHECK(name, cond) do { checks++; \
    if (!(cond)) { fails++; printf("  FAIL: %s\n", name); } \
    else printf("  ok: %s\n", name); } while (0)

static void check_close(const char *name, double got, double want, double tol){
    checks++;
    if (!(fabs(got - want) <= tol)){
        fails++; printf("  FAIL: %s got=%.12g want=%.12g\n", name, got, want);
    } else printf("  ok: %s\n", name);
}
static void check_shape(const char *name, MlTensor *t, const int *shape, int ndim){
    int ok = t != NULL, numel = 1;
    for (int i = 0; i < ndim; i++){ numel *= shape[i]; if (ok && ml_dim(t, i) != shape[i]) ok = 0; }
    if (ok && ml_numel(t) != numel) ok = 0;
    CHECK(name, ok);
}

/* ---- finite-difference harness ----
 * An EvalFn builds a fresh graph from x (split into params inside),
 * returns the scalar loss, and if grad != NULL fills analytic grad. */
typedef double (*EvalFn)(const double *x, double *grad);

static MlTensor *leaf(MlCtx *c, const double *data, const int *shape, int ndim,
                      MlTensor **param_out){
    MlTensor *p = ml_param(data, shape, ndim);
    *param_out = p;
    return ml_use_param(c, p);
}
/* loss = sum(t * w), w distinct per position so no grad component hides */
static MlTensor *wsum(MlCtx *c, MlTensor *t, const int *shape, int ndim){
    int n = 1; for (int i = 0; i < ndim; i++) n *= shape[i];
    double w[64];
    for (int i = 0; i < n; i++) w[i] = 0.9 + 0.37*i - 0.11*(i % 3);
    return ml_sum(c, ml_mul(c, t, ml_tensor(c, w, shape, ndim)));
}
static double finish(MlCtx *c, MlTensor *loss, MlTensor **ps,
                     const int *counts, int np, double *grad){
    double v = ml_scalar(loss);
    if (grad){
        ml_backward(loss);
        int off = 0;
        for (int i = 0; i < np; i++){
            memcpy(grad + off, ml_param_grad(ps[i]), counts[i]*sizeof(double));
            off += counts[i];
        }
    }
    ml_ctx_free(c);
    for (int i = 0; i < np; i++) ml_param_free(ps[i]);
    return v;
}
static void gradcheck(const char *name, EvalFn fn, const double *x, int n){
    double *analytic = malloc(n*sizeof(double));
    double *xp = malloc(n*sizeof(double));
    memcpy(xp, x, n*sizeof(double));
    fn(x, analytic);
    double maxd = 0, eps = 1e-6;
    for (int i = 0; i < n; i++){
        double orig = xp[i];
        xp[i] = orig + eps; double fp = fn(xp, NULL);
        xp[i] = orig - eps; double fm = fn(xp, NULL);
        xp[i] = orig;
        double fd = (fp - fm)/(2*eps);
        double d = fabs(fd - analytic[i]);
        if (d > maxd) maxd = d;
    }
    printf("  %s grad max diff vs FD: %.3e\n", name, maxd);
    checks++;
    if (!(maxd < 1e-6)){ fails++; printf("  FAIL: %s gradient\n", name); }
    free(analytic); free(xp);
}

/* ---- eval cases ---- */
static int unary_kind; /* 0 exp 1 log 2 sqrt 3 pow_scalar(1.7) 4 pow_scalar(-0.5) */
static double eval_unary(const double *x, double *grad){
    int s[2] = {2, 3};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, s, 2, &p);
    MlTensor *t = unary_kind==0 ? ml_exp(c, a) :
                  unary_kind==1 ? ml_log(c, a) :
                  unary_kind==2 ? ml_sqrt(c, a) :
                  unary_kind==3 ? ml_pow_scalar(c, a, 1.7) :
                                  ml_pow_scalar(c, a, -0.5);
    int counts[1] = {6}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, t, s, 2), ps, counts, 1, grad);
}
static double eval_pow_bcast(const double *x, double *grad){
    int sa[2] = {3,1}, sb[2] = {1,4}, so[2] = {3,4};
    MlCtx *c = ml_ctx_new(); MlTensor *pa, *pb;
    MlTensor *a = leaf(c, x, sa, 2, &pa);
    MlTensor *b = leaf(c, x+3, sb, 2, &pb);
    int counts[2] = {3,4}; MlTensor *ps[2] = {pa,pb};
    return finish(c, wsum(c, ml_pow(c, a, b), so, 2), ps, counts, 2, grad);
}
static double eval_bcast_31_14(const double *x, double *grad){
    int sa[2] = {3,1}, sb[2] = {1,4}, so[2] = {3,4};
    MlCtx *c = ml_ctx_new(); MlTensor *pa, *pb;
    MlTensor *a = leaf(c, x, sa, 2, &pa);
    MlTensor *b = leaf(c, x+3, sb, 2, &pb);
    MlTensor *t = ml_add(c, ml_mul(c, a, b), ml_div(c, a, b));
    int counts[2] = {3,4}; MlTensor *ps[2] = {pa,pb};
    return finish(c, wsum(c, t, so, 2), ps, counts, 2, grad);
}
static double eval_scalar_3d(const double *x, double *grad){
    int sa[1] = {1}, sb[3] = {2,3,2};
    MlCtx *c = ml_ctx_new(); MlTensor *pa, *pb;
    MlTensor *a = leaf(c, x, sa, 1, &pa);
    MlTensor *b = leaf(c, x+1, sb, 3, &pb);
    MlTensor *t = ml_add(c, ml_mul(c, a, b), a);
    int counts[2] = {1,12}; MlTensor *ps[2] = {pa,pb};
    return finish(c, wsum(c, t, sb, 3), ps, counts, 2, grad);
}
static double eval_gather_axis1(const double *x, double *grad){
    int sa[2] = {3,4}, so[2] = {3,3}; int idx[3] = {2,0,2};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, sa, 2, &p);
    int counts[1] = {12}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, ml_gather(c, a, idx, 3, 1), so, 2), ps, counts, 1, grad);
}
static double eval_gather_axis0(const double *x, double *grad){
    int sa[2] = {4,3}, so[2] = {3,3}; int idx[3] = {3,1,3};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, sa, 2, &p);
    int counts[1] = {12}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, ml_gather(c, a, idx, 3, -2), so, 2), ps, counts, 1, grad);
}
static double eval_scatter_axis1(const double *x, double *grad){
    int sb[2] = {2,4}, su[2] = {2,3}; int idx[3] = {3,0,3};
    MlCtx *c = ml_ctx_new(); MlTensor *pb, *pu;
    MlTensor *base = leaf(c, x, sb, 2, &pb);
    MlTensor *upd = leaf(c, x+8, su, 2, &pu);
    int counts[2] = {8,6}; MlTensor *ps[2] = {pb,pu};
    return finish(c, wsum(c, ml_scatter_add(c, base, idx, upd, 1), sb, 2),
                  ps, counts, 2, grad);
}
static double eval_scatter_axis0(const double *x, double *grad){
    int sb[2] = {4,3}, su[2] = {3,3}; int idx[3] = {2,0,2};
    MlCtx *c = ml_ctx_new(); MlTensor *pb, *pu;
    MlTensor *base = leaf(c, x, sb, 2, &pb);
    MlTensor *upd = leaf(c, x+12, su, 2, &pu);
    int counts[2] = {12,9}; MlTensor *ps[2] = {pb,pu};
    return finish(c, wsum(c, ml_scatter_add(c, base, idx, upd, -2), sb, 2),
                  ps, counts, 2, grad);
}
static int r_axis, r_keepdim, r_mean, r_shape[2], r_ndim;
static double eval_reduce(const double *x, double *grad){
    int sa[2] = {3,4};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, sa, 2, &p);
    MlTensor *t = r_mean ? ml_mean_axis(c, a, r_axis, r_keepdim)
                         : ml_sum_axis(c, a, r_axis, r_keepdim);
    int counts[1] = {12}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, t, r_shape, r_ndim), ps, counts, 1, grad);
}
static int r1_mean, r1_keepdim;
static double eval_reduce_1d(const double *x, double *grad){
    int sa[1] = {5}, so[1] = {1};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, sa, 1, &p);
    MlTensor *t = r1_mean ? ml_mean_axis(c, a, -1, r1_keepdim)
                          : ml_sum_axis(c, a, 0, r1_keepdim);
    int counts[1] = {5}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, t, so, 1), ps, counts, 1, grad);
}
static double eval_combo(const double *x, double *grad){
    /* sqrt(a^2 + b) broadcast, then mean over axis 1 keepdim */
    int sa[2] = {2,3}, sb[1] = {3}, so[2] = {2,1};
    MlCtx *c = ml_ctx_new(); MlTensor *pa, *pb;
    MlTensor *a = leaf(c, x, sa, 2, &pa);
    MlTensor *b = leaf(c, x+6, sb, 1, &pb);
    MlTensor *t = ml_mean_axis(c, ml_sqrt(c, ml_add(c, ml_pow_scalar(c, a, 2.0), b)), 1, 1);
    int counts[2] = {6,3}; MlTensor *ps[2] = {pa,pb};
    return finish(c, wsum(c, t, so, 2), ps, counts, 2, grad);
}
static double eval_gather_mean(const double *x, double *grad){
    int sa[2] = {3,4}, so[1] = {3}; int idx[3] = {1,1,3};
    MlCtx *c = ml_ctx_new(); MlTensor *p;
    MlTensor *a = leaf(c, x, sa, 2, &p);
    MlTensor *t = ml_mean_axis(c, ml_gather(c, a, idx, 3, -1), -1, 0);
    int counts[1] = {12}; MlTensor *ps[1] = {p};
    return finish(c, wsum(c, t, so, 1), ps, counts, 1, grad);
}

static void test_forward(void){
    MlCtx *c = ml_ctx_new();
    double xv[3] = {0.5, 1.0, 2.0}; int s3[1] = {3};
    MlTensor *a = ml_tensor(c, xv, s3, 1);
    const double *d;
    d = ml_data(ml_exp(c, a));
    check_close("exp forward", d[0]+d[1]+d[2], exp(0.5)+exp(1.0)+exp(2.0), 1e-12);
    d = ml_data(ml_log(c, a));
    check_close("log forward", d[2], log(2.0), 1e-12);
    d = ml_data(ml_sqrt(c, a));
    check_close("sqrt forward", d[0], sqrt(0.5), 1e-12);
    d = ml_data(ml_pow_scalar(c, a, 3.0));
    check_close("pow_scalar forward", d[2], 8.0, 1e-12);
    d = ml_data(ml_pow_scalar(c, a, 0.0));
    check_close("pow_scalar p=0 forward", d[0]+d[1]+d[2], 3.0, 1e-12);

    /* pow broadcasting (3,1) ^ (1,4) -> (3,4) */
    double av[3] = {2,3,4}, bv[4] = {0.5,1,2,3};
    int sa[2] = {3,1}, sb[2] = {1,4}, so[2] = {3,4};
    MlTensor *pa = ml_tensor(c, av, sa, 2), *pb = ml_tensor(c, bv, sb, 2);
    MlTensor *pw = ml_pow(c, pa, pb);
    check_shape("pow broadcast shape (3,1)^(1,4)", pw, so, 2);
    d = ml_data(pw);
    check_close("pow broadcast [0,0]=sqrt2", d[0], sqrt(2.0), 1e-12);
    check_close("pow broadcast [2,3]=64", d[11], 64.0, 1e-12);
    MlTensor *mu = ml_mul(c, pa, pb);
    check_shape("mul broadcast shape (3,1)*(1,4)", mu, so, 2);
    check_close("mul broadcast [1,2]=6", ml_data(mu)[6], 6.0, 1e-12);

    /* scalar {1} against 3D */
    double sv[1] = {2.5}, tv[12];
    for (int i = 0; i < 12; i++) tv[i] = i + 1;
    int s1[1] = {1}, s3d[3] = {2,3,2};
    MlTensor *sc = ml_tensor(c, sv, s1, 1), *t3 = ml_tensor(c, tv, s3d, 3);
    MlTensor *r = ml_add(c, sc, t3);
    check_shape("scalar {1} + 3D shape", r, s3d, 3);
    check_close("scalar {1} + 3D value", ml_data(r)[11], 14.5, 1e-12);
    r = ml_mul(c, t3, sc);
    check_close("3D * scalar {1} value", ml_data(r)[0], 2.5, 1e-12);

    /* gather forward, axis 1 and -1 agree */
    double gv[12]; for (int i = 0; i < 12; i++) gv[i] = i;
    int sg[2] = {3,4}, sgo[2] = {3,3}; int idx[3] = {2,0,2};
    MlTensor *g = ml_tensor(c, gv, sg, 2);
    MlTensor *g1 = ml_gather(c, g, idx, 3, 1);
    MlTensor *g2 = ml_gather(c, g, idx, 3, -1);
    check_shape("gather shape", g1, sgo, 2);
    d = ml_data(g1);
    CHECK("gather values axis=1", d[0]==2 && d[1]==0 && d[2]==2 && d[4]==4 && d[8]==10);
    CHECK("gather axis=-1 same", memcmp(d, ml_data(g2), 9*sizeof(double)) == 0);
    int idx0[2] = {2,0}; int sgo0[2] = {2,4};
    MlTensor *g0 = ml_gather(c, g, idx0, 2, 0);
    check_shape("gather axis=0 shape", g0, sgo0, 2);
    CHECK("gather axis=0 values", ml_data(g0)[0]==8 && ml_data(g0)[7]==3);

    /* scatter_add forward with repeated index */
    double basev[8] = {0,0,0,0, 10,10,10,10};
    double updv[6] = {1,2,3, 4,5,6};
    int sbase[2] = {2,4}, supd[2] = {2,3}; int sidx[3] = {3,0,3};
    MlTensor *scat = ml_scatter_add(c, ml_tensor(c, basev, sbase, 2), sidx,
                                    ml_tensor(c, updv, supd, 2), 1);
    check_shape("scatter_add shape", scat, sbase, 2);
    d = ml_data(scat);
    CHECK("scatter_add values (repeats add)",
          d[0]==2 && d[1]==0 && d[3]==4 && d[4]==15 && d[7]==20);

    /* axis reductions: values + shapes */
    double rv[12]; for (int i = 0; i < 12; i++) rv[i] = i + 1; /* 3x4 */
    MlTensor *rm = ml_tensor(c, rv, sg, 2);
    int sh1[2] = {1,4}, sh2[1] = {3}, sh3[2] = {3,1}, sh4[1] = {4};
    MlTensor *t;
    t = ml_sum_axis(c, rm, 0, 1);
    check_shape("sum_axis0 keepdim shape", t, sh1, 2);
    CHECK("sum_axis0 keepdim values", ml_data(t)[0]==15 && ml_data(t)[3]==24);
    t = ml_sum_axis(c, rm, 1, 0);
    check_shape("sum_axis1 no-keepdim shape", t, sh2, 1);
    CHECK("sum_axis1 values", ml_data(t)[0]==10 && ml_data(t)[2]==42);
    t = ml_mean_axis(c, rm, -1, 1);
    check_shape("mean_axis-1 keepdim shape", t, sh3, 2);
    check_close("mean_axis-1 value", ml_data(t)[1], 6.5, 1e-12);
    t = ml_mean_axis(c, rm, 0, 0);
    check_shape("mean_axis0 no-keepdim shape", t, sh4, 1);
    check_close("mean_axis0 value", ml_data(t)[0], 5.0, 1e-12);
    t = ml_sum_axis(c, rm, -2, 0);
    CHECK("sum_axis-2 == axis0", ml_data(t)[0]==15 && ml_numel(t)==4);
    /* 1-D reduction without keepdim -> {1} */
    int s5[1] = {5}, sone[1] = {1};
    double v5[5] = {1,2,3,4,5};
    MlTensor *one = ml_tensor(c, v5, s5, 1);
    t = ml_sum_axis(c, one, 0, 0);
    check_shape("sum_axis 1D no-keepdim shape {1}", t, sone, 1);
    check_close("sum_axis 1D value", ml_scalar(t), 15.0, 1e-12);
    t = ml_mean_axis(c, one, -1, 0);
    check_close("mean_axis 1D value", ml_scalar(t), 3.0, 1e-12);
    ml_ctx_free(c);
}

static void test_known_grads(void){
    /* gather repeated index: loss=sum(gather rows {1,1,0}) of a 2x3
     * => grad row0 = 1s, row1 = 2s */
    MlCtx *c = ml_ctx_new();
    double av[6] = {1,2,3,4,5,6}; int sa[2] = {2,3}; int idx[3] = {1,1,0};
    MlTensor *p = ml_param(av, sa, 2);
    MlTensor *loss = ml_sum(c, ml_gather(c, ml_use_param(c, p), idx, 3, 0));
    ml_backward(loss);
    double *g = ml_param_grad(p);
    CHECK("gather repeat-index grad accumulates",
          g[0]==1 && g[1]==1 && g[2]==1 && g[3]==2 && g[4]==2 && g[5]==2);
    ml_ctx_free(c); ml_param_free(p);

    /* scatter_add known grads: loss = sum(out * w), w = 1..8
     * base grad = w; updates grad = w gathered at indices {3,0,3} */
    c = ml_ctx_new();
    double basev[8] = {0}, updv[6] = {1,2,3,4,5,6}, w[8] = {1,2,3,4,5,6,7,8};
    int sbase[2] = {2,4}, supd[2] = {2,3}; int sidx[3] = {3,0,3};
    MlTensor *pb = ml_param(basev, sbase, 2), *pu = ml_param(updv, supd, 2);
    MlTensor *out = ml_scatter_add(c, ml_use_param(c, pb), sidx,
                                   ml_use_param(c, pu), 1);
    loss = ml_sum(c, ml_mul(c, out, ml_tensor(c, w, sbase, 2)));
    ml_backward(loss);
    double *gb = ml_param_grad(pb), *gu = ml_param_grad(pu);
    CHECK("scatter_add base grad = w", memcmp(gb, w, sizeof w) == 0);
    CHECK("scatter_add updates grad = gathered w",
          gu[0]==4 && gu[1]==1 && gu[2]==4 && gu[3]==8 && gu[4]==5 && gu[5]==8);
    ml_ctx_free(c); ml_param_free(pb); ml_param_free(pu);
}

static void test_invalid(void){
    MlCtx *c = ml_ctx_new();
    double v[12]; for (int i = 0; i < 12; i++) v[i] = i + 1;
    int s3[1] = {3}, s4[1] = {4}, s23[2] = {2,3}, s43[2] = {4,3};
    int s31[2] = {3,1}, s42[2] = {4,2};
    MlTensor *a3 = ml_tensor(c, v, s3, 1), *a4 = ml_tensor(c, v, s4, 1);
    MlTensor *a23 = ml_tensor(c, v, s23, 2), *a43 = ml_tensor(c, v, s43, 2);
    MlTensor *a31 = ml_tensor(c, v, s31, 2), *a42 = ml_tensor(c, v, s42, 2);
    CHECK("incompatible add {3}+{4} -> NULL", ml_add(c, a3, a4) == NULL);
    CHECK("incompatible sub {3}-{4} -> NULL", ml_sub(c, a3, a4) == NULL);
    CHECK("incompatible mul (2,3)*(4,3) -> NULL", ml_mul(c, a23, a43) == NULL);
    CHECK("incompatible div (2,3)/(4,3) -> NULL", ml_div(c, a23, a43) == NULL);
    CHECK("incompatible pow (3,1)^(4,2) -> NULL", ml_pow(c, a31, a42) == NULL);
    CHECK("binary NULL arg -> NULL", ml_add(c, NULL, a3) == NULL && ml_pow(c, a3, NULL) == NULL);

    int idx_ok[2] = {0,1}, idx_bad[2] = {0,3}, idx_neg[1] = {-1};
    CHECK("gather index out of range -> NULL", ml_gather(c, a23, idx_bad, 2, 1) == NULL);
    CHECK("gather negative index -> NULL", ml_gather(c, a23, idx_neg, 1, 0) == NULL);
    CHECK("gather bad axis -> NULL", ml_gather(c, a23, idx_ok, 2, 2) == NULL);
    CHECK("gather axis -3 on 2D -> NULL", ml_gather(c, a23, idx_ok, 2, -3) == NULL);
    CHECK("gather n=0 -> NULL", ml_gather(c, a23, idx_ok, 0, 1) == NULL);
    CHECK("gather NULL indices -> NULL", ml_gather(c, a23, NULL, 2, 1) == NULL);

    int supd_bad[2] = {3,2}; /* axis=1: rows must match base rows=2 */
    MlTensor *upd_bad = ml_tensor(c, v, supd_bad, 2);
    int supd_ok[2] = {2,2};
    MlTensor *upd_ok = ml_tensor(c, v, supd_ok, 2);
    CHECK("scatter_add shape mismatch -> NULL",
          ml_scatter_add(c, a23, idx_ok, upd_bad, 1) == NULL);
    CHECK("scatter_add index out of range -> NULL",
          ml_scatter_add(c, a23, idx_bad, upd_ok, 1) == NULL);
    CHECK("scatter_add bad axis -> NULL",
          ml_scatter_add(c, a23, idx_ok, upd_ok, 5) == NULL);
    CHECK("scatter_add ndim mismatch -> NULL",
          ml_scatter_add(c, a23, idx_ok, a3, 1) == NULL);

    CHECK("sum_axis bad axis -> NULL", ml_sum_axis(c, a23, 2, 0) == NULL);
    CHECK("mean_axis axis -3 on 2D -> NULL", ml_mean_axis(c, a23, -3, 1) == NULL);
    CHECK("unary NULL -> NULL", ml_exp(c, NULL) == NULL && ml_log(NULL, a3) == NULL);
    CHECK("pow_scalar NULL -> NULL", ml_pow_scalar(c, NULL, 2.0) == NULL);
    ml_ctx_free(c);
}

int main(void){
    printf("test_tensor2\n");
    test_forward();
    test_known_grads();
    test_invalid();

    double xu[6] = {0.4, 0.9, 1.3, 1.8, 0.6, 2.2};
    const char *unames[5] = {"exp","log","sqrt","pow_scalar(1.7)","pow_scalar(-0.5)"};
    for (int k = 0; k < 5; k++){
        unary_kind = k;
        gradcheck(unames[k], eval_unary, xu, 6);
    }
    double xpow[7] = {0.7, 1.4, 2.0, 0.5, 1.0, 1.7, 2.3};
    gradcheck("pow broadcast (3,1)^(1,4)", eval_pow_bcast, xpow, 7);
    double xb[7] = {0.8, 1.5, 2.1, 0.6, 1.2, 1.9, 2.6};
    gradcheck("broadcast (3,1) vs (1,4) mul+div", eval_bcast_31_14, xb, 7);
    double xs[13] = {1.7, 0.3,0.8,1.1,1.6,0.5,1.9,0.7,1.3,2.0,0.9,1.4,0.6};
    gradcheck("scalar {1} vs 3D", eval_scalar_3d, xs, 13);
    double xg[12] = {0.3,1.1,0.7,1.9, 1.4,0.5,2.0,0.9, 0.6,1.7,1.2,0.4};
    gradcheck("gather axis=1 repeats", eval_gather_axis1, xg, 12);
    gradcheck("gather axis=-2 repeats", eval_gather_axis0, xg, 12);
    double xsc[14] = {0.3,1.1,0.7,1.9,1.4,0.5,2.0,0.9, 0.6,1.7,1.2,0.4,1.0,0.8};
    gradcheck("scatter_add axis=1 repeats", eval_scatter_axis1, xsc, 14);
    double xsc0[21];
    for (int i = 0; i < 21; i++) xsc0[i] = 0.3 + 0.13*i;
    gradcheck("scatter_add axis=-2 repeats", eval_scatter_axis0, xsc0, 21);

    struct { const char *name; int axis, keep, mean, shape[2], ndim; } rcases[5] = {
        {"sum_axis0 keepdim",    0, 1, 0, {1,4}, 2},
        {"sum_axis1 no-keepdim", 1, 0, 0, {3,0}, 1},
        {"mean_axis-1 keepdim", -1, 1, 1, {3,1}, 2},
        {"mean_axis0 no-keepdim",0, 0, 1, {4,0}, 1},
        {"sum_axis-2 no-keepdim",-2,0, 0, {4,0}, 1},
    };
    for (int i = 0; i < 5; i++){
        r_axis = rcases[i].axis; r_keepdim = rcases[i].keep; r_mean = rcases[i].mean;
        r_shape[0] = rcases[i].shape[0]; r_shape[1] = rcases[i].shape[1];
        r_ndim = rcases[i].ndim;
        gradcheck(rcases[i].name, eval_reduce, xg, 12);
    }
    double x1[5] = {0.5, 1.5, 2.5, 1.0, 2.0};
    r1_mean = 0; r1_keepdim = 0; gradcheck("sum_axis 1D no-keepdim", eval_reduce_1d, x1, 5);
    r1_mean = 1; r1_keepdim = 1; gradcheck("mean_axis 1D keepdim", eval_reduce_1d, x1, 5);

    double xcombo[9] = {0.6,1.2,0.9, 1.7,0.4,1.1, 0.5,1.0,1.5};
    gradcheck("combo sqrt(a^2+b) mean_axis", eval_combo, xcombo, 9);
    gradcheck("combo gather+mean_axis", eval_gather_mean, xg, 12);

    printf("%s: %d checks, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
