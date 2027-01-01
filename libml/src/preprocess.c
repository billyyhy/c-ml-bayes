/* Preprocessing + pipeline. See include/libml.h. */
#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int cmp_double(const void *a, const void *b){
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}
static int cmp_int(const void *a, const void *b){
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

/* ================= Imputer ================= */
struct MlImputer { double *fill; int d; };

MlImputer *ml_imputer_fit(const double *X, int n, int d, MlImputeStrategy strategy){
    if (!X || n <= 0 || d <= 0) return NULL;
    if (strategy != ML_IMPUTE_MEAN && strategy != ML_IMPUTE_MEDIAN) return NULL;
    MlImputer *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->d = d;
    m->fill = calloc((size_t)d, sizeof(double));
    double *col = malloc((size_t)n * sizeof(double));
    if (!m->fill || !col){ free(col); ml_imputer_free(m); return NULL; }
    for (int j = 0; j < d; j++){
        int cnt = 0;
        for (int i = 0; i < n; i++){
            double v = X[(size_t)i*d+j];
            if (!isnan(v)) col[cnt++] = v;
        }
        if (cnt == 0){ m->fill[j] = 0.0; continue; }
        if (strategy == ML_IMPUTE_MEAN){
            double s = 0;
            for (int i = 0; i < cnt; i++) s += col[i];
            m->fill[j] = s / cnt;
        } else {
            qsort(col, (size_t)cnt, sizeof(double), cmp_double);
            m->fill[j] = (cnt % 2) ? col[cnt/2]
                                   : 0.5*(col[cnt/2-1] + col[cnt/2]);
        }
    }
    free(col);
    return m;
}
void ml_imputer_transform(const MlImputer *m, double *X, int n){
    if (!m || !X || n <= 0) return;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m->d; j++){
            double *v = &X[(size_t)i*m->d+j];
            if (isnan(*v)) *v = m->fill[j];
        }
}
const double *ml_imputer_fill_values(const MlImputer *m){ return m ? m->fill : NULL; }
int ml_imputer_dim(const MlImputer *m){ return m ? m->d : 0; }
void ml_imputer_free(MlImputer *m){ if (m){ free(m->fill); free(m); } }

/* ================= MinMaxScaler ================= */
struct MlMinMaxScaler { double *mn, *mx; int d; };

MlMinMaxScaler *ml_minmax_scaler_fit(const double *X, int n, int d){
    if (!X || n <= 0 || d <= 0) return NULL;
    MlMinMaxScaler *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->d = d;
    m->mn = malloc((size_t)d * sizeof(double));
    m->mx = malloc((size_t)d * sizeof(double));
    if (!m->mn || !m->mx){ ml_minmax_scaler_free(m); return NULL; }
    for (int j = 0; j < d; j++){
        double lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < n; i++){
            double v = X[(size_t)i*d+j];
            if (isnan(v)) continue;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (lo == INFINITY){ lo = 0.0; hi = 0.0; } /* all-NaN column */
        m->mn[j] = lo; m->mx[j] = hi;
    }
    return m;
}
void ml_minmax_scaler_transform(const MlMinMaxScaler *m, double *X, int n){
    if (!m || !X || n <= 0) return;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m->d; j++){
            double *v = &X[(size_t)i*m->d+j];
            double range = m->mx[j] - m->mn[j];
            if (range == 0.0){ if (!isnan(*v)) *v = 0.0; }
            else *v = (*v - m->mn[j]) / range;
        }
}
const double *ml_minmax_scaler_min(const MlMinMaxScaler *m){ return m ? m->mn : NULL; }
const double *ml_minmax_scaler_max(const MlMinMaxScaler *m){ return m ? m->mx : NULL; }
int ml_minmax_scaler_dim(const MlMinMaxScaler *m){ return m ? m->d : 0; }
void ml_minmax_scaler_free(MlMinMaxScaler *m){
    if (m){ free(m->mn); free(m->mx); free(m); }
}

/* ================= OneHotEncoder ================= */
struct MlOneHot { int k; };

MlOneHot *ml_onehot_fit(const int *codes, int n, int n_categories){
    if (!codes || n <= 0 || n_categories < 0) return NULL;
    int k = n_categories;
    if (k == 0){
        int mx = -1;
        for (int i = 0; i < n; i++) if (codes[i] > mx) mx = codes[i];
        if (mx < 0) return NULL;
        k = mx + 1;
    }
    MlOneHot *m = malloc(sizeof *m);
    if (!m) return NULL;
    m->k = k;
    return m;
}
void ml_onehot_transform(const MlOneHot *m, const int *codes, int n, double *out){
    if (!m || !codes || !out || n <= 0) return;
    memset(out, 0, (size_t)n * m->k * sizeof(double));
    for (int i = 0; i < n; i++)
        if (codes[i] >= 0 && codes[i] < m->k)
            out[(size_t)i*m->k + codes[i]] = 1.0;
}
int ml_onehot_n_categories(const MlOneHot *m){ return m ? m->k : 0; }
void ml_onehot_free(MlOneHot *m){ free(m); }

/* ================= OrdinalEncoder ================= */
struct MlOrdinal { int *cats; int k; };

MlOrdinal *ml_ordinal_fit(const int *codes, int n){
    if (!codes || n <= 0) return NULL;
    int *sorted = malloc((size_t)n * sizeof(int));
    if (!sorted) return NULL;
    memcpy(sorted, codes, (size_t)n * sizeof(int));
    qsort(sorted, (size_t)n, sizeof(int), cmp_int);
    int k = 0;
    for (int i = 0; i < n; i++)
        if (i == 0 || sorted[i] != sorted[i-1]) sorted[k++] = sorted[i];
    MlOrdinal *m = calloc(1, sizeof *m);
    if (!m){ free(sorted); return NULL; }
    m->cats = sorted; m->k = k;
    return m;
}
void ml_ordinal_transform(const MlOrdinal *m, const int *codes, int n, int *out){
    if (!m || !codes || !out || n <= 0) return;
    for (int i = 0; i < n; i++){
        int lo = 0, hi = m->k - 1, found = -1;
        while (lo <= hi){
            int mid = lo + (hi - lo)/2;
            if (m->cats[mid] == codes[i]){ found = mid; break; }
            if (m->cats[mid] < codes[i]) lo = mid + 1; else hi = mid - 1;
        }
        out[i] = found;
    }
}
int ml_ordinal_n_categories(const MlOrdinal *m){ return m ? m->k : 0; }
const int *ml_ordinal_categories(const MlOrdinal *m){ return m ? m->cats : NULL; }
void ml_ordinal_free(MlOrdinal *m){ if (m){ free(m->cats); free(m); } }

/* ================= Pipeline ================= */
struct MlPipeline {
    int d, classes;
    MlPipeModel model;
    MlImputer *imputer;          /* NULL if impute == NONE */
    MlScaler std_scaler;         /* valid if scaler == STANDARD */
    MlMinMaxScaler *mm_scaler;   /* non-NULL if scaler == MINMAX */
    MlPipeScaler scaler_kind;
    double *coef; double intercept; /* logistic */
    MlForest *forest;               /* RF */
    MlGbm *gbm;                     /* GBM */
};

MlPipelineConfig ml_pipeline_config_default(void){
    MlPipelineConfig c;
    memset(&c, 0, sizeof c);
    c.impute = ML_PIPE_IMPUTE_MEAN;
    c.scaler = ML_PIPE_SCALE_STANDARD;
    c.model  = ML_PIPE_LOGISTIC;
    c.seed = 42;
    c.logistic_lr = 0.5;  c.logistic_iters = 1000; c.logistic_l2 = 1e-4;
    c.rf_n_estimators = 100; c.rf_max_depth = -1;  c.rf_min_samples_leaf = 1;
    c.gbm_n_estimators = 100; c.gbm_learning_rate = 0.1;
    c.gbm_max_depth = 3; c.gbm_min_samples_leaf = 1; c.gbm_subsample = 1.0;
    return c;
}

/* Copy X and apply fitted imputer + scaler. Caller frees. */
static double *pipe_transform_copy(const MlPipeline *m, const double *X, int n){
    double *Z = malloc((size_t)n * m->d * sizeof(double));
    if (!Z) return NULL;
    memcpy(Z, X, (size_t)n * m->d * sizeof(double));
    if (m->imputer) ml_imputer_transform(m->imputer, Z, n);
    if (m->scaler_kind == ML_PIPE_SCALE_STANDARD)
        ml_scaler_transform(&m->std_scaler, Z, n);
    else if (m->scaler_kind == ML_PIPE_SCALE_MINMAX)
        ml_minmax_scaler_transform(m->mm_scaler, Z, n);
    return Z;
}

MlPipeline *ml_pipeline_fit(const double *X, const int *y, int n, int d,
                            int classes, const MlPipelineConfig *cfg_in){
    if (!X || !y || n <= 0 || d <= 0 || classes < 2) return NULL;
    MlPipelineConfig cfg = cfg_in ? *cfg_in : ml_pipeline_config_default();
    if (cfg.impute != ML_PIPE_IMPUTE_NONE && cfg.impute != ML_PIPE_IMPUTE_MEAN &&
        cfg.impute != ML_PIPE_IMPUTE_MEDIAN) return NULL;
    if (cfg.scaler != ML_PIPE_SCALE_NONE && cfg.scaler != ML_PIPE_SCALE_STANDARD &&
        cfg.scaler != ML_PIPE_SCALE_MINMAX) return NULL;
    if (cfg.model != ML_PIPE_LOGISTIC && cfg.model != ML_PIPE_RF &&
        cfg.model != ML_PIPE_GBM) return NULL;
    if (classes > 2 && cfg.model != ML_PIPE_RF) return NULL; /* binary-only models */
    for (int i = 0; i < n; i++)
        if (y[i] < 0 || y[i] >= classes) return NULL;
    if (cfg.impute == ML_PIPE_IMPUTE_NONE)
        for (size_t i = 0; i < (size_t)n * d; i++)
            if (isnan(X[i])) return NULL;

    MlPipeline *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->d = d; m->classes = classes; m->model = cfg.model;
    m->scaler_kind = cfg.scaler;

    if (cfg.impute != ML_PIPE_IMPUTE_NONE){
        m->imputer = ml_imputer_fit(X, n, d,
            cfg.impute == ML_PIPE_IMPUTE_MEAN ? ML_IMPUTE_MEAN : ML_IMPUTE_MEDIAN);
        if (!m->imputer){ ml_pipeline_free(m); return NULL; }
    }

    /* Working copy: imputed, then scaler fitted on it and applied. */
    double *Z = malloc((size_t)n * d * sizeof(double));
    if (!Z){ ml_pipeline_free(m); return NULL; }
    memcpy(Z, X, (size_t)n * d * sizeof(double));
    if (m->imputer) ml_imputer_transform(m->imputer, Z, n);
    if (cfg.scaler == ML_PIPE_SCALE_STANDARD){
        ml_scaler_fit(&m->std_scaler, Z, n, d);
        if (!m->std_scaler.mean || !m->std_scaler.scale){
            free(Z); ml_pipeline_free(m); return NULL;
        }
        ml_scaler_transform(&m->std_scaler, Z, n);
    } else if (cfg.scaler == ML_PIPE_SCALE_MINMAX){
        m->mm_scaler = ml_minmax_scaler_fit(Z, n, d);
        if (!m->mm_scaler){ free(Z); ml_pipeline_free(m); return NULL; }
        ml_minmax_scaler_transform(m->mm_scaler, Z, n);
    }

    MlRng rng; ml_rng_seed(&rng, cfg.seed);
    int ok = 1;
    if (cfg.model == ML_PIPE_LOGISTIC){
        m->coef = malloc((size_t)d * sizeof(double));
        if (!m->coef) ok = 0;
        else {
            double lr = cfg.logistic_lr > 0 ? cfg.logistic_lr : 0.5;
            int iters = cfg.logistic_iters > 0 ? cfg.logistic_iters : 1000;
            double l2 = cfg.logistic_l2 >= 0 ? cfg.logistic_l2 : 1e-4;
            if (ml_logistic_regression_fit(Z, y, n, d, lr, iters, l2,
                                           m->coef, &m->intercept) != 0) ok = 0;
        }
    } else if (cfg.model == ML_PIPE_RF){
        MlForestConfig fc;
        fc.n_estimators = cfg.rf_n_estimators > 0 ? cfg.rf_n_estimators : 100;
        fc.max_depth = cfg.rf_max_depth == 0 ? -1 : cfg.rf_max_depth;
        fc.min_samples_leaf = cfg.rf_min_samples_leaf > 0 ? cfg.rf_min_samples_leaf : 1;
        fc.max_features = 0; /* sqrt(d) */
        fc.bootstrap = 1;
        fc.n_threads = 0; /* all cores */
        m->forest = ml_forest_classifier_fit(Z, y, n, d, classes, &fc, &rng);
        if (!m->forest) ok = 0;
    } else { /* GBM */
        MlGbmConfig gc;
        gc.n_estimators = cfg.gbm_n_estimators > 0 ? cfg.gbm_n_estimators : 100;
        gc.learning_rate = cfg.gbm_learning_rate > 0 ? cfg.gbm_learning_rate : 0.1;
        gc.max_depth = cfg.gbm_max_depth > 0 ? cfg.gbm_max_depth : 3;
        gc.min_samples_leaf = cfg.gbm_min_samples_leaf > 0 ? cfg.gbm_min_samples_leaf : 1;
        gc.subsample = (cfg.gbm_subsample > 0 && cfg.gbm_subsample <= 1)
                       ? cfg.gbm_subsample : 1.0;
        m->gbm = ml_gbm_classifier_fit(Z, y, n, d, &gc, &rng);
        if (!m->gbm) ok = 0;
    }
    free(Z);
    if (!ok){ ml_pipeline_free(m); return NULL; }
    return m;
}

void ml_pipeline_predict_proba(const MlPipeline *m, const double *X, int n, double *out){
    if (!m || !X || !out || n <= 0) return;
    double *Z = pipe_transform_copy(m, X, n);
    if (!Z){ memset(out, 0, (size_t)n * m->classes * sizeof(double)); return; }
    if (m->model == ML_PIPE_RF){
        ml_forest_predict_proba(m->forest, Z, n, out);
    } else {
        /* Binary models give P(y=1) per row; expand to n x 2. */
        double *p1 = malloc((size_t)n * sizeof(double));
        if (!p1){ free(Z); memset(out, 0, (size_t)n * m->classes * sizeof(double)); return; }
        if (m->model == ML_PIPE_LOGISTIC)
            ml_logistic_predict_proba(Z, n, m->d, m->coef, m->intercept, p1);
        else
            ml_gbm_predict_proba(m->gbm, Z, n, p1);
        for (int i = 0; i < n; i++){
            out[(size_t)i*2+0] = 1.0 - p1[i];
            out[(size_t)i*2+1] = p1[i];
        }
        free(p1);
    }
    free(Z);
}

void ml_pipeline_predict_class(const MlPipeline *m, const double *X, int n, int *out){
    if (!m || !X || !out || n <= 0) return;
    double *proba = malloc((size_t)n * m->classes * sizeof(double));
    if (!proba){ for (int i = 0; i < n; i++) out[i] = 0; return; }
    ml_pipeline_predict_proba(m, X, n, proba);
    for (int i = 0; i < n; i++){
        int best = 0;
        for (int c = 1; c < m->classes; c++)
            if (proba[(size_t)i*m->classes+c] > proba[(size_t)i*m->classes+best]) best = c;
        out[i] = best;
    }
    free(proba);
}

int ml_pipeline_classes(const MlPipeline *m){ return m ? m->classes : 0; }
int ml_pipeline_dim(const MlPipeline *m){ return m ? m->d : 0; }
void ml_pipeline_free(MlPipeline *m){
    if (!m) return;
    ml_imputer_free(m->imputer);
    if (m->scaler_kind == ML_PIPE_SCALE_STANDARD) ml_scaler_free(&m->std_scaler);
    ml_minmax_scaler_free(m->mm_scaler);
    free(m->coef);
    ml_forest_free(m->forest);
    ml_gbm_free(m->gbm);
    free(m);
}
