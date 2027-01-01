#include "libml.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Resolve a requested thread count: <=0 = all cores, capped at the
 * OpenMP maximum; always 1 in OPENMP=0 (pure-libm) builds. */
static int ml_resolve_threads(int want){
#ifdef _OPENMP
    int mx = omp_get_max_threads();
    if (want <= 0) return mx;
    return want < mx ? want : mx;
#else
    (void)want;
    return 1;
#endif
}
/* splitmix64 finaliser: decorrelates sequential seed material. */
static uint64_t ml_splitmix64(uint64_t z){
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ---------- CART core ----------
 * One tree type for classification (leaf class distribution) and
 * regression (leaf mean). Exact split search over sorted feature
 * values, midpoint thresholds. No histogram approximation. */
typedef struct {
    int feature;          /* -1 = leaf */
    double threshold;
    int left, right;
    double value;         /* regression leaf value / majority class */
    double *proba;        /* classifier leaf distribution, or NULL */
} Node;
struct MlTree {
    Node *nodes; int n_nodes, cap;
    int d, classes;       /* classes=0 -> regressor */
};
typedef struct {
    const double *X; const double *y; const int *yc;
    int n, d, classes;
    MlTreeConfig cfg; MlRng *rng;
    MlTree *tree;
} BuildCtx;

static int new_node(MlTree *t){
    if (t->n_nodes >= t->cap){
        t->cap = t->cap ? t->cap*2 : 64;
        t->nodes = realloc(t->nodes, t->cap*sizeof(Node));
    }
    int i = t->n_nodes++;
    memset(&t->nodes[i], 0, sizeof(Node));
    t->nodes[i].feature = -1; t->nodes[i].left = t->nodes[i].right = -1;
    return i;
}
static double impurity_cls(const int *counts, int total, int classes, MlCriterion crit){
    if (total == 0) return 0;
    double imp = 0;
    for (int c = 0; c < classes; c++){
        double p = (double)counts[c]/total;
        if (p <= 0) continue;
        if (crit == ML_CRITERION_ENTROPY) imp -= p*log2(p);
        else imp += p*(1-p);
    }
    return imp;
}
typedef struct { double v; int idx; } ValIdx;
static int cmp_val(const void *a, const void *b){
    double d = ((const ValIdx*)a)->v - ((const ValIdx*)b)->v;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}

static int build(BuildCtx *bc, int *idx, int n, int depth){
    MlTree *t = bc->tree;
    int node_i = new_node(t);
    /* leaf statistics */
    if (bc->classes > 0){
        int *counts = calloc(bc->classes, sizeof(int));
        for (int i = 0; i < n; i++) counts[bc->yc[idx[i]]]++;
        t->nodes[node_i].proba = malloc(bc->classes*sizeof(double));
        int best = 0;
        for (int c = 0; c < bc->classes; c++){
            t->nodes[node_i].proba[c] = (double)counts[c]/n;
            if (counts[c] > counts[best]) best = c;
        }
        t->nodes[node_i].value = best;
        free(counts);
    } else {
        double s = 0; for (int i = 0; i < n; i++) s += bc->y[idx[i]];
        t->nodes[node_i].value = s/n;
    }
    int min_leaf = bc->cfg.min_samples_leaf > 0 ? bc->cfg.min_samples_leaf : 1;
    if (n < 2*min_leaf) return node_i;
    if (bc->cfg.max_depth >= 0 && depth >= bc->cfg.max_depth) return node_i;
    /* pure node? */
    if (bc->classes > 0){
        int pure = 1;
        for (int i = 1; i < n; i++) if (bc->yc[idx[i]] != bc->yc[idx[0]]) { pure = 0; break; }
        if (pure) return node_i;
    }
    /* feature subsampling */
    int d = bc->d;
    int *feats = malloc(d*sizeof(int));
    for (int j = 0; j < d; j++) feats[j] = j;
    int n_feats = d;
    if (bc->cfg.max_features > 0 && bc->cfg.max_features < d){
        n_feats = bc->cfg.max_features;
        for (int j = 0; j < n_feats; j++){
            int r = j + ml_rng_int(bc->rng, d-j);
            int tmp = feats[j]; feats[j] = feats[r]; feats[r] = tmp;
        }
    }
    double best_gain = 1e-12; int best_feat = -1; double best_thr = 0;
    ValIdx *sorted = malloc(n*sizeof(ValIdx));
    /* parent impurity */
    double parent_imp;
    int *tot_counts = NULL;
    double tot_sum = 0, tot_sumsq = 0;
    if (bc->classes > 0){
        tot_counts = calloc(bc->classes, sizeof(int));
        for (int i = 0; i < n; i++) tot_counts[bc->yc[idx[i]]]++;
        parent_imp = impurity_cls(tot_counts, n, bc->classes, bc->cfg.criterion);
    } else {
        for (int i = 0; i < n; i++){ tot_sum += bc->y[idx[i]]; tot_sumsq += bc->y[idx[i]]*bc->y[idx[i]]; }
        parent_imp = tot_sumsq/n - (tot_sum/n)*(tot_sum/n);
    }
    for (int fj = 0; fj < n_feats; fj++){
        int f = feats[fj];
        for (int i = 0; i < n; i++){ sorted[i].v = bc->X[idx[i]*d+f]; sorted[i].idx = idx[i]; }
        qsort(sorted, n, sizeof(ValIdx), cmp_val);
        int *lc = bc->classes ? calloc(bc->classes, sizeof(int)) : NULL;
        double lsum = 0, lsumsq = 0;
        for (int i = 0; i < n-1; i++){
            int id = sorted[i].idx;
            if (bc->classes) lc[bc->yc[id]]++;
            else { lsum += bc->y[id]; lsumsq += bc->y[id]*bc->y[id]; }
            if (sorted[i].v == sorted[i+1].v) continue;
            int nl = i+1, nr = n-nl;
            if (nl < min_leaf || nr < min_leaf) continue;
            double imp;
            if (bc->classes){
                int *rc = malloc(bc->classes*sizeof(int));
                for (int c = 0; c < bc->classes; c++) rc[c] = tot_counts[c]-lc[c];
                imp = (nl*impurity_cls(lc,nl,bc->classes,bc->cfg.criterion)
                     + nr*impurity_cls(rc,nr,bc->classes,bc->cfg.criterion))/n;
                free(rc);
            } else {
                double rsum = tot_sum-lsum, rsumsq = tot_sumsq-lsumsq;
                double vl = lsumsq/nl - (lsum/nl)*(lsum/nl);
                double vr = rsumsq/nr - (rsum/nr)*(rsum/nr);
                imp = (nl*vl + nr*vr)/n;
            }
            double gain = parent_imp - imp;
            if (gain > best_gain){
                best_gain = gain; best_feat = f;
                best_thr = 0.5*(sorted[i].v + sorted[i+1].v);
            }
        }
        free(lc);
    }
    free(sorted); free(feats); free(tot_counts);
    if (best_feat < 0) return node_i;
    int *lidx = malloc(n*sizeof(int)), *ridx = malloc(n*sizeof(int));
    int nl = 0, nr = 0;
    for (int i = 0; i < n; i++){
        if (bc->X[idx[i]*d+best_feat] <= best_thr) lidx[nl++] = idx[i];
        else ridx[nr++] = idx[i];
    }
    if (nl == 0 || nr == 0){ free(lidx); free(ridx); return node_i; }
    int left = build(bc, lidx, nl, depth+1);
    int right = build(bc, ridx, nr, depth+1);
    free(lidx); free(ridx);
    /* nodes array may have moved; re-index */
    t->nodes[node_i].feature = best_feat;
    t->nodes[node_i].threshold = best_thr;
    t->nodes[node_i].left = left;
    t->nodes[node_i].right = right;
    return node_i;
}
static MlTree *tree_fit(const double *X, const double *y, const int *yc,
                        int n, int d, int classes, const MlTreeConfig *cfg,
                        MlRng *rng, const int *sample_idx, int sample_n){
    MlTree *t = calloc(1, sizeof(MlTree));
    t->d = d; t->classes = classes;
    BuildCtx bc = { X, y, yc, n, d, classes, *cfg, rng, t };
    int *idx = malloc(sample_n*sizeof(int));
    if (sample_idx) memcpy(idx, sample_idx, sample_n*sizeof(int));
    else for (int i = 0; i < sample_n; i++) idx[i] = i;
    build(&bc, idx, sample_n, 0);
    free(idx);
    return t;
}
MlTree *ml_tree_classifier_fit(const double *X, const int *y, int n, int d,
                               int classes, const MlTreeConfig *cfg, MlRng *rng){
    return tree_fit(X, NULL, y, n, d, classes, cfg, rng, NULL, n);
}
MlTree *ml_tree_regressor_fit(const double *X, const double *y, int n, int d,
                              const MlTreeConfig *cfg, MlRng *rng){
    return tree_fit(X, y, NULL, n, d, 0, cfg, rng, NULL, n);
}
static const Node *leaf_of(const MlTree *t, const double *x){
    int i = 0;
    while (t->nodes[i].feature >= 0){
        i = x[t->nodes[i].feature] <= t->nodes[i].threshold
          ? t->nodes[i].left : t->nodes[i].right;
    }
    return &t->nodes[i];
}
void ml_tree_predict(const MlTree *t, const double *X, int n, double *out){
    for (int i = 0; i < n; i++) out[i] = leaf_of(t, X+i*t->d)->value;
}
void ml_tree_predict_class(const MlTree *t, const double *X, int n, int *out){
    for (int i = 0; i < n; i++) out[i] = (int)leaf_of(t, X+i*t->d)->value;
}
void ml_tree_predict_proba(const MlTree *t, const double *X, int n, double *proba){
    for (int i = 0; i < n; i++){
        const Node *nd = leaf_of(t, X+i*t->d);
        for (int c = 0; c < t->classes; c++)
            proba[i*t->classes+c] = nd->proba ? nd->proba[c] : (c == (int)nd->value);
    }
}
int ml_tree_n_nodes(const MlTree *t){ return t->n_nodes; }
void ml_tree_free(MlTree *t){
    if (!t) return;
    for (int i = 0; i < t->n_nodes; i++) free(t->nodes[i].proba);
    free(t->nodes); free(t);
}

/* ---------- Random forest ----------
 * Parallelism: trees are built concurrently (OpenMP, if compiled
 * in). Determinism across thread counts is by construction:
 *  - per-tree seeds are derived sequentially from the caller's rng
 *    (splitmix64-style) before the parallel loop, so tree e's
 *    bootstrap sample and feature subsampling depend only on e and
 *    the initial rng state, never on scheduling;
 *  - OOB votes are accumulated per row in tree order (rows are the
 *    parallel unit), so the floating-point summation order for each
 *    row is fixed;
 *  - predict/proba likewise sum over trees in order within each row.
 * Hence predictions, probabilities and the OOB score are bitwise
 * identical for any n_threads (and in OPENMP=0 builds). */
struct MlForest {
    MlTree **trees; int n_trees, d, classes;
    double oob;           /* -1 unavailable */
    int n_threads;        /* resolved thread count for predict */
};
static MlForest *forest_fit(const double *X, const double *y, const int *yc,
                            int n, int d, int classes,
                            const MlForestConfig *cfg, MlRng *rng){
    MlForest *f = calloc(1, sizeof(MlForest));
    f->n_trees = cfg->n_estimators; f->d = d; f->classes = classes; f->oob = -1;
    f->n_threads = ml_resolve_threads(cfg->n_threads);
    f->trees = malloc(cfg->n_estimators*sizeof(MlTree*));
    int max_feat = cfg->max_features;
    if (max_feat <= 0)
        max_feat = classes > 0 ? (int)sqrt((double)d) : d/3;
    if (max_feat < 1) max_feat = 1;
    MlTreeConfig tc = { cfg->max_depth, cfg->min_samples_leaf, max_feat,
                        classes > 0 ? ML_CRITERION_GINI : ML_CRITERION_MSE };
    int nt = cfg->n_estimators;
    /* Derive per-tree seeds sequentially from the caller's rng.
     * Advancing rng->s by the splitmix64 golden increment per tree
     * and finalising gives well-separated streams; the caller's rng
     * is left advanced by nt steps (documented behaviour change vs
     * the old single-stream draw). */
    uint64_t *tree_seed = malloc((size_t)nt*sizeof(uint64_t));
    for (int e = 0; e < nt; e++){
        rng->s += 0x9E3779B97F4A7C15ULL;
        tree_seed[e] = ml_splitmix64(rng->s);
    }
    int want_oob = cfg->bootstrap && classes > 0;
    /* inbag[e*n + i]: was row i in tree e's bootstrap sample?
     * Kept so OOB votes can be merged afterwards in tree order. */
    char *inbag = want_oob ? calloc((size_t)nt*n, 1) : NULL;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(f->n_threads)
#endif
    for (int e = 0; e < nt; e++){
        MlRng trng; ml_rng_seed(&trng, (unsigned long long)tree_seed[e]);
        int *sample = malloc(n*sizeof(int));
        if (cfg->bootstrap){
            for (int i = 0; i < n; i++){
                sample[i] = ml_rng_int(&trng, n);
                if (inbag) inbag[(size_t)e*n + sample[i]] = 1;
            }
        } else for (int i = 0; i < n; i++) sample[i] = i;
        f->trees[e] = tree_fit(X, y, yc, n, d, classes, &tc, &trng, sample, n);
        free(sample);
    }
    free(tree_seed);
    if (want_oob){
        /* Row-parallel merge: each row sums its OOB trees' leaf
         * distributions in tree order -> fixed summation order,
         * bitwise independent of thread count. */
        int *oob_correct = calloc(n, sizeof(int));
        int *oob_counted = calloc(n, sizeof(int));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,64) num_threads(f->n_threads) if(n >= 512)
#endif
        for (int i = 0; i < n; i++){
            double *votes = calloc(classes, sizeof(double));
            int cnt = 0;
            for (int e = 0; e < nt; e++){
                if (inbag[(size_t)e*n + i]) continue;
                const Node *nd = leaf_of(f->trees[e], X + (size_t)i*d);
                for (int c = 0; c < classes; c++)
                    votes[c] += nd->proba ? nd->proba[c]
                                          : (c == (int)nd->value);
                cnt++;
            }
            if (cnt > 0){
                int best = 0;
                for (int c = 1; c < classes; c++)
                    if (votes[c] > votes[best]) best = c;
                oob_counted[i] = 1;
                oob_correct[i] = (best == yc[i]);
            }
            free(votes);
        }
        int correct = 0, counted = 0;
        for (int i = 0; i < n; i++){ correct += oob_correct[i]; counted += oob_counted[i]; }
        if (counted) f->oob = (double)correct/counted;
        free(oob_correct); free(oob_counted);
    }
    free(inbag);
    return f;
}
MlForest *ml_forest_classifier_fit(const double *X, const int *y, int n, int d,
                                   int classes, const MlForestConfig *cfg, MlRng *rng){
    return forest_fit(X, NULL, y, n, d, classes, cfg, rng);
}
MlForest *ml_forest_regressor_fit(const double *X, const double *y, int n, int d,
                                  const MlForestConfig *cfg, MlRng *rng){
    return forest_fit(X, y, NULL, n, d, 0, cfg, rng);
}
/* Row-parallel predict: within a row, trees are summed in order
 * (value / n_trees accumulated per tree, exactly as the old
 * sequential version), so results are bitwise thread-count
 * independent. Parallel only for large n to avoid team overhead. */
void ml_forest_predict(const MlForest *f, const double *X, int n, double *out){
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,64) num_threads(f->n_threads) if(n >= 512)
#endif
    for (int i = 0; i < n; i++){
        double acc = 0;
        for (int e = 0; e < f->n_trees; e++)
            acc += leaf_of(f->trees[e], X + (size_t)i*f->d)->value / f->n_trees;
        out[i] = acc;
    }
}
void ml_forest_predict_proba(const MlForest *f, const double *X, int n, double *proba){
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,64) num_threads(f->n_threads) if(n >= 512)
#endif
    for (int i = 0; i < n; i++){
        double *row = proba + (size_t)i*f->classes;
        for (int c = 0; c < f->classes; c++) row[c] = 0;
        for (int e = 0; e < f->n_trees; e++){
            const Node *nd = leaf_of(f->trees[e], X + (size_t)i*f->d);
            for (int c = 0; c < f->classes; c++)
                row[c] += (nd->proba ? nd->proba[c]
                                     : (c == (int)nd->value)) / f->n_trees;
        }
    }
}
void ml_forest_predict_class(const MlForest *f, const double *X, int n, int *out){
    double *proba = malloc((size_t)n*f->classes*sizeof(double));
    ml_forest_predict_proba(f, X, n, proba);
    for (int i = 0; i < n; i++){
        int best = 0;
        for (int c = 1; c < f->classes; c++)
            if (proba[i*f->classes+c] > proba[i*f->classes+best]) best = c;
        out[i] = best;
    }
    free(proba);
}
double ml_forest_oob_score(const MlForest *f){ return f->oob; }
void ml_forest_free(MlForest *f){
    if (!f) return;
    for (int e = 0; e < f->n_trees; e++) ml_tree_free(f->trees[e]);
    free(f->trees); free(f);
}

/* ---------- Gradient boosting ---------- */
struct MlGbm {
    MlTree **trees; int n_trees, d;
    double init, lr; int classifier;
};
static MlGbm *gbm_fit(const double *X, const double *y, int n, int d,
                      const MlGbmConfig *cfg, MlRng *rng, int classifier){
    MlGbm *g = calloc(1, sizeof(MlGbm));
    g->n_trees = cfg->n_estimators; g->d = d; g->lr = cfg->learning_rate;
    g->classifier = classifier;
    g->trees = malloc(cfg->n_estimators*sizeof(MlTree*));
    double mean = 0; for (int i = 0; i < n; i++) mean += y[i]; mean /= n;
    if (classifier){
        double p = mean < 1e-6 ? 1e-6 : mean > 1-1e-6 ? 1-1e-6 : mean;
        g->init = log(p/(1-p));
    } else g->init = mean;
    double *F = malloc(n*sizeof(double)), *resid = malloc(n*sizeof(double));
    for (int i = 0; i < n; i++) F[i] = g->init;
    MlTreeConfig tc = { cfg->max_depth, cfg->min_samples_leaf, 0, ML_CRITERION_MSE };
    int *sample = malloc(n*sizeof(int));
    for (int e = 0; e < cfg->n_estimators; e++){
        for (int i = 0; i < n; i++){
            if (classifier){
                double p = 1.0/(1.0+exp(-F[i]));
                resid[i] = y[i] - p;
            } else resid[i] = y[i] - F[i];
        }
        int sn = n;
        if (cfg->subsample < 1.0){
            sn = (int)(cfg->subsample*n); if (sn < 10) sn = n < 10 ? n : 10;
            for (int i = 0; i < n; i++) sample[i] = i;
            for (int i = 0; i < sn; i++){
                int r = i + ml_rng_int(rng, n-i);
                int tmp = sample[i]; sample[i] = sample[r]; sample[r] = tmp;
            }
            g->trees[e] = tree_fit(X, resid, NULL, n, d, 0, &tc, rng, sample, sn);
        } else {
            g->trees[e] = tree_fit(X, resid, NULL, n, d, 0, &tc, rng, NULL, n);
        }
        if (classifier){
            /* Newton leaf values: sum(r) / sum(p(1-p)) per leaf */
            MlTree *t = g->trees[e];
            double *num = calloc(t->n_nodes, sizeof(double));
            double *den = calloc(t->n_nodes, sizeof(double));
            for (int i = 0; i < n; i++){
                int node_i = 0;
                const double *x = X + i*d;
                while (t->nodes[node_i].feature >= 0)
                    node_i = x[t->nodes[node_i].feature] <= t->nodes[node_i].threshold
                           ? t->nodes[node_i].left : t->nodes[node_i].right;
                double p = 1.0/(1.0+exp(-F[i]));
                num[node_i] += resid[i];
                den[node_i] += p*(1-p);
            }
            for (int i = 0; i < t->n_nodes; i++)
                if (t->nodes[i].feature < 0 && den[i] > 1e-12)
                    t->nodes[i].value = num[i]/den[i];
            free(num); free(den);
        }
        double *pred = malloc(n*sizeof(double));
        ml_tree_predict(g->trees[e], X, n, pred);
        for (int i = 0; i < n; i++) F[i] += cfg->learning_rate*pred[i];
        free(pred);
    }
    free(F); free(resid); free(sample);
    return g;
}
MlGbm *ml_gbm_regressor_fit(const double *X, const double *y, int n, int d,
                            const MlGbmConfig *cfg, MlRng *rng){
    return gbm_fit(X, y, n, d, cfg, rng, 0);
}
MlGbm *ml_gbm_classifier_fit(const double *X, const int *y, int n, int d,
                             const MlGbmConfig *cfg, MlRng *rng){
    double *yd = malloc(n*sizeof(double));
    for (int i = 0; i < n; i++) yd[i] = y[i];
    MlGbm *g = gbm_fit(X, yd, n, d, cfg, rng, 1);
    free(yd); return g;
}
void ml_gbm_predict(const MlGbm *g, const double *X, int n, double *out){
    for (int i = 0; i < n; i++) out[i] = g->init;
    double *tmp = malloc(n*sizeof(double));
    for (int e = 0; e < g->n_trees; e++){
        ml_tree_predict(g->trees[e], X, n, tmp);
        for (int i = 0; i < n; i++) out[i] += g->lr*tmp[i];
    }
    free(tmp);
}
void ml_gbm_predict_proba(const MlGbm *g, const double *X, int n, double *out){
    ml_gbm_predict(g, X, n, out);
    for (int i = 0; i < n; i++) out[i] = 1.0/(1.0+exp(-out[i]));
}
void ml_gbm_predict_class(const MlGbm *g, const double *X, int n, int *out){
    double *p = malloc(n*sizeof(double));
    ml_gbm_predict_proba(g, X, n, p);
    for (int i = 0; i < n; i++) out[i] = p[i] >= 0.5;
    free(p);
}
void ml_gbm_free(MlGbm *g){
    if (!g) return;
    for (int e = 0; e < g->n_trees; e++) ml_tree_free(g->trees[e]);
    free(g->trees); free(g);
}
