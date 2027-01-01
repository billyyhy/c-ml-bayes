/* Tests for libml.h: preprocessing, pipeline, HPO. */
#include "libml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int failures = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)){ printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                  printf(__VA_ARGS__); printf("\n"); failures++; } \
} while (0)
static int close_to(double a, double b, double tol){ return fabs(a-b) <= tol; }

/* ---------- Imputer ---------- */
static void test_imputer(void){
    /* col0: 1,2,100,NaN -> mean 103/3, median 2
       col1: 10,20,NaN,40 -> mean 70/3, median 20
       col2: all NaN -> fill 0 */
    double X[] = {1,10,NAN, 2,20,NAN, 100,NAN,NAN, NAN,40,NAN};
    MlImputer *mean = ml_imputer_fit(X, 4, 3, ML_IMPUTE_MEAN);
    MlImputer *med  = ml_imputer_fit(X, 4, 3, ML_IMPUTE_MEDIAN);
    CHECK(mean && med, "imputer fit returned NULL");
    if (!mean || !med) return;
    const double *fm = ml_imputer_fill_values(mean);
    const double *fd = ml_imputer_fill_values(med);
    printf("imputer mean fills   = [%.6f %.6f %.6f] (expect 34.333333 23.333333 0)\n",
           fm[0], fm[1], fm[2]);
    printf("imputer median fills = [%.6f %.6f %.6f] (expect 2 20 0)\n",
           fd[0], fd[1], fd[2]);
    CHECK(close_to(fm[0], 103.0/3, 1e-12) && close_to(fm[1], 70.0/3, 1e-12) && fm[2]==0,
          "mean fill values wrong");
    CHECK(fd[0]==2 && fd[1]==20 && fd[2]==0, "median fill values wrong");
    double Z[12]; memcpy(Z, X, sizeof Z);
    ml_imputer_transform(mean, Z, 4);
    for (int i = 0; i < 12; i++) CHECK(!isnan(Z[i]), "NaN left after impute at %d", i);
    CHECK(close_to(Z[9], 103.0/3, 1e-12) && close_to(Z[7], 70.0/3, 1e-12),
          "transform filled wrong cells");
    CHECK(Z[0]==1 && Z[6]==100, "transform modified non-NaN cells");
    /* even-count median: 1,2,3,10 -> 2.5 */
    double W[] = {1,2,3,10};
    MlImputer *m2 = ml_imputer_fit(W, 4, 1, ML_IMPUTE_MEDIAN);
    CHECK(m2 && ml_imputer_fill_values(m2)[0] == 2.5, "even median != 2.5");
    ml_imputer_free(mean); ml_imputer_free(med); ml_imputer_free(m2);
}

/* ---------- MinMaxScaler ---------- */
static void test_minmax(void){
    double X[] = {2,5,7, 4,5,9, 6,5,11}; /* col1 constant */
    MlMinMaxScaler *m = ml_minmax_scaler_fit(X, 3, 3);
    CHECK(m != NULL, "minmax fit NULL");
    if (!m) return;
    double Z[9]; memcpy(Z, X, sizeof Z);
    ml_minmax_scaler_transform(m, Z, 3);
    printf("minmax row0=[%.3f %.3f %.3f] row1=[%.3f %.3f %.3f] row2=[%.3f %.3f %.3f]\n",
           Z[0],Z[1],Z[2], Z[3],Z[4],Z[5], Z[6],Z[7],Z[8]);
    CHECK(Z[0]==0 && Z[3]==0.5 && Z[6]==1, "minmax col0 not [0,0.5,1]");
    CHECK(Z[1]==0 && Z[4]==0 && Z[7]==0, "constant column not mapped to 0");
    CHECK(Z[2]==0 && Z[5]==0.5 && Z[8]==1, "minmax col2 not [0,0.5,1]");
    for (int i = 0; i < 9; i++)
        CHECK(Z[i] >= 0 && Z[i] <= 1, "minmax output outside [0,1]");
    double out_of_range[] = {8, 5, 5}; /* extrapolates: 1.5, 0, -0.5 */
    ml_minmax_scaler_transform(m, out_of_range, 1);
    CHECK(close_to(out_of_range[0],1.5,1e-12) && close_to(out_of_range[2],-0.5,1e-12),
          "minmax extrapolation wrong: %g %g", out_of_range[0], out_of_range[2]);
    ml_minmax_scaler_free(m);
}

/* ---------- OneHot / Ordinal ---------- */
static void test_encoders(void){
    int fit_codes[] = {0,2,1,2};
    MlOneHot *oh = ml_onehot_fit(fit_codes, 4, 0); /* auto k=3 */
    CHECK(oh && ml_onehot_n_categories(oh) == 3, "onehot auto k != 3");
    int codes[] = {2,5,-1,0};
    double out[12];
    ml_onehot_transform(oh, codes, 4, out);
    double expect[] = {0,0,1, 0,0,0, 0,0,0, 1,0,0};
    CHECK(memcmp(out, expect, sizeof expect) == 0,
          "onehot rows wrong (incl. unknown code -> all zero)");
    MlOneHot *oh5 = ml_onehot_fit(fit_codes, 4, 5);
    CHECK(oh5 && ml_onehot_n_categories(oh5) == 5, "onehot explicit k != 5");
    ml_onehot_free(oh); ml_onehot_free(oh5);

    int oc_fit[] = {10,3,10,7}; /* sorted uniques 3,7,10 */
    MlOrdinal *od = ml_ordinal_fit(oc_fit, 4);
    CHECK(od && ml_ordinal_n_categories(od) == 3, "ordinal k != 3");
    int oc[] = {10,3,99,7,-5};
    int oout[5];
    ml_ordinal_transform(od, oc, 5, oout);
    printf("ordinal [10,3,99,7,-5] -> [%d %d %d %d %d] (expect 2 0 -1 1 -1)\n",
           oout[0],oout[1],oout[2],oout[3],oout[4]);
    CHECK(oout[0]==2 && oout[1]==0 && oout[2]==-1 && oout[3]==1 && oout[4]==-1,
          "ordinal mapping wrong");
    ml_ordinal_free(od);
}

/* ---------- Pipeline ---------- */
/* Binary data, wild scale differences + 10% NaNs.
 * y in {0,1}; x0 ~ N(+-2,1)*1000, x1 ~ N(+-1,1)*0.001, x2 noise*10. */
static void gen_binary(MlRng *rng, int n, double *X, int *y){
    for (int i = 0; i < n; i++){
        y[i] = i % 2;
        double s = y[i] ? 1.0 : -1.0;
        X[i*3+0] = (s*2.0 + ml_rng_normal(rng)) * 1000.0;
        X[i*3+1] = (s*1.0 + ml_rng_normal(rng)) * 0.001;
        X[i*3+2] = ml_rng_normal(rng) * 10.0;
        for (int j = 0; j < 3; j++)
            if (ml_rng_uniform(rng) < 0.10) X[i*3+j] = NAN;
    }
}
static void test_pipeline(void){
    enum { NTR = 300, NTE = 200 };
    double *Xtr = malloc(NTR*3*sizeof(double)), *Xte = malloc(NTE*3*sizeof(double));
    int *ytr = malloc(NTR*sizeof(int)), *yte = malloc(NTE*sizeof(int));
    int *pred = malloc(NTE*sizeof(int));
    double *proba = malloc(NTE*2*sizeof(double));
    MlRng rng; ml_rng_seed(&rng, 12345);
    gen_binary(&rng, NTR, Xtr, ytr);
    gen_binary(&rng, NTE, Xte, yte);

    struct { MlPipeModel model; MlPipeScaler scaler; const char *name; } cases[] = {
        { ML_PIPE_LOGISTIC, ML_PIPE_SCALE_STANDARD, "logistic+standard" },
        { ML_PIPE_LOGISTIC, ML_PIPE_SCALE_MINMAX,   "logistic+minmax" },
        { ML_PIPE_RF,       ML_PIPE_SCALE_NONE,     "rf+none" },
        { ML_PIPE_GBM,      ML_PIPE_SCALE_STANDARD, "gbm+standard" },
    };
    for (size_t c = 0; c < sizeof cases/sizeof *cases; c++){
        MlPipelineConfig cfg = ml_pipeline_config_default();
        cfg.model = cases[c].model;
        cfg.scaler = cases[c].scaler;
        cfg.impute = ML_PIPE_IMPUTE_MEAN;
        MlPipeline *p = ml_pipeline_fit(Xtr, ytr, NTR, 3, 2, &cfg);
        CHECK(p != NULL, "pipeline %s fit NULL", cases[c].name);
        if (!p) continue;
        ml_pipeline_predict_class(p, Xte, NTE, pred);
        ml_pipeline_predict_proba(p, Xte, NTE, proba);
        double acc = ml_accuracy(yte, pred, NTE);
        double rowsum_err = 0;
        for (int i = 0; i < NTE; i++){
            double e = fabs(proba[i*2] + proba[i*2+1] - 1.0);
            if (e > rowsum_err) rowsum_err = e;
        }
        printf("pipeline %-18s test acc=%.4f  max|proba rowsum-1|=%.2e\n",
               cases[c].name, acc, rowsum_err);
        CHECK(acc > 0.9, "pipeline %s acc %.4f <= 0.9", cases[c].name, acc);
        CHECK(rowsum_err < 1e-9, "pipeline %s proba rows do not sum to 1", cases[c].name);
        ml_pipeline_free(p);
    }

    /* Multiclass: RF works, logistic/GBM must return NULL. */
    enum { NM = 300 };
    double *Xm = malloc(NM*2*sizeof(double));
    int *ym = malloc(NM*sizeof(int)), *pm = malloc(NM*sizeof(int));
    MlRng rng2; ml_rng_seed(&rng2, 777);
    const double centres[3][2] = {{0,0},{6,0},{0,6}};
    for (int i = 0; i < NM; i++){
        ym[i] = i % 3;
        Xm[i*2+0] = centres[ym[i]][0] + ml_rng_normal(&rng2);
        Xm[i*2+1] = centres[ym[i]][1] + ml_rng_normal(&rng2);
        if (ml_rng_uniform(&rng2) < 0.05) Xm[i*2+0] = NAN;
    }
    MlPipelineConfig cfg = ml_pipeline_config_default();
    cfg.model = ML_PIPE_RF; cfg.impute = ML_PIPE_IMPUTE_MEDIAN;
    MlPipeline *p = ml_pipeline_fit(Xm, ym, NM, 2, 3, &cfg);
    CHECK(p != NULL, "multiclass RF pipeline NULL");
    if (p){
        ml_pipeline_predict_class(p, Xm, NM, pm);
        double acc = ml_accuracy(ym, pm, NM);
        printf("pipeline rf 3-class train acc=%.4f\n", acc);
        CHECK(acc > 0.9, "multiclass RF acc %.4f <= 0.9", acc);
        ml_pipeline_free(p);
    }
    cfg.model = ML_PIPE_LOGISTIC;
    CHECK(ml_pipeline_fit(Xm, ym, NM, 2, 3, &cfg) == NULL,
          "logistic with classes=3 must return NULL");
    cfg.model = ML_PIPE_GBM;
    CHECK(ml_pipeline_fit(Xm, ym, NM, 2, 3, &cfg) == NULL,
          "GBM with classes=3 must return NULL");
    /* NaN + impute NONE must be refused. */
    cfg = ml_pipeline_config_default();
    cfg.impute = ML_PIPE_IMPUTE_NONE;
    CHECK(ml_pipeline_fit(Xtr, ytr, NTR, 3, 2, &cfg) == NULL,
          "NaN data with impute=NONE must return NULL");

    free(Xtr); free(Xte); free(ytr); free(yte); free(pred); free(proba);
    free(Xm); free(ym); free(pm);
}

/* ---------- HPO ---------- */
static double quad_obj(const double *p, int dim, void *ctx){
    (void)dim; (void)ctx;
    double dx = p[0] - 0.5, dy = p[1] + 1.0;
    return -(dx*dx) - 2.0*dy*dy; /* max 0 at (0.5,-1) */
}
static double branin_obj(const double *p, int dim, void *ctx){
    (void)dim; (void)ctx;
    const double pi = 3.14159265358979323846;
    double x1 = p[0], x2 = p[1];
    double a = 1.0, b = 5.1/(4*pi*pi), c = 5.0/pi, r = 6.0, s = 10.0,
           t = 1.0/(8*pi);
    double f = a*pow(x2 - b*x1*x1 + c*x1 - r, 2)
             + s*(1-t)*cos(x1) + s;
    return -f; /* global min of Branin = 0.397887 -> max here -0.397887 */
}
static void test_hpo(void){
    double best[2], score;
    double grid[] = {-1.0, -0.5, 0.0, 0.5, 1.0};
    int rc = ml_grid_search(quad_obj, NULL, grid, 2, 5, best, &score);
    printf("grid search best=(%.3f,%.3f) score=%.6f (expect (0.5,-1) 0)\n",
           best[0], best[1], score);
    CHECK(rc == 0 && best[0] == 0.5 && best[1] == -1.0 && score == 0.0,
          "grid search did not find exact optimum grid point");

    double lo[] = {-2,-2}, hi[] = {2,2};
    MlRng rng; ml_rng_seed(&rng, 2027);
    rc = ml_random_search(quad_obj, NULL, lo, hi, 2, 5000, &rng, best, &score);
    printf("random search (5000 iters) best=(%.4f,%.4f) score=%.6f (optimum 0)\n",
           best[0], best[1], score);
    CHECK(rc == 0 && score > -0.01, "random search score %.6f <= -0.01", score);

    /* Branin: x1 in [-5,10], x2 in [0,15], global min 0.397887.
     * Threshold: found Branin value < 1.0 (score > -1) within
     * 5 LHS init + 30 EI rounds, fixed seed. */
    double blo[] = {-5, 0}, bhi[] = {10, 15};
    MlRng brng; ml_rng_seed(&brng, 42);
    rc = ml_bayes_opt(branin_obj, NULL, blo, bhi, 2, 5, 30, &brng, best, &score);
    printf("bayes opt Branin best=(%.4f,%.4f) branin=%.6f (global min 0.397887)\n",
           best[0], best[1], -score);
    CHECK(rc == 0 && score > -1.0,
          "bayes opt Branin value %.6f >= 1.0 threshold", -score);
}

int main(void){
    test_imputer();
    test_minmax();
    test_encoders();
    test_pipeline();
    test_hpo();
    if (failures){ printf("FAIL (%d checks)\n", failures); return 1; }
    printf("PASS\n");
    return 0;
}
