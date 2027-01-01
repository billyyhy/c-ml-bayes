/* trees2.c - histogram GBM + permutation importance. See libml.h.
 *
 * Engine notes (XGBoost/LightGBM/CatBoost-style upgrade):
 * - Regularised second-order gain/leaf values (L1 soft threshold,
 *   L2 lambda, gamma, min_child_weight, max_delta_step), monotone
 *   constraints via inherited output bounds.
 * - Level-wise and leaf-wise (best-first) growth, oblivious trees.
 * - Histogram subtraction: smaller child scanned, larger child =
 *   parent - smaller. Feature-parallel histogram build and split
 *   search under OpenMP (build-time optional); per-feature work is
 *   done by one thread in row order and split choice is merged
 *   deterministically, so results do not depend on thread count.
 * - Row subsample, colsample_bytree/bylevel, DART tree dropout,
 *   ordered target encoding for categorical features.
 */
#include "model_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_BINS_CAP 256
#define MAX_CAT_CODES ML_MAX_CAT_CODES
#define MIN_GAIN 1e-12
#define MISSING_BIN 0xFFFF
#define MAX_DEPTH_CAP 32
#define OBLIVIOUS_MAX_DEPTH 12

int ml_hist_gbm_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
static int resolve_threads(int want) {
#ifdef _OPENMP
    int mx = omp_get_max_threads();
    if (want <= 0) return mx;
    return want < mx ? want : mx;
#else
    (void)want;
    return 1;
#endif
}

/* ---------------- tree storage ---------------- */
/* Node/Tree/MlHistGbm layout lives in model_internal.h (shared with
 * efb.c / onnx.c). */
typedef MlGbmNode Node;
typedef MlGbmTree Tree;

MlHistGbmConfig ml_hist_gbm_default_config(void) {
    MlHistGbmConfig c;
    memset(&c, 0, sizeof c);
    c.n_estimators = 200;
    c.learning_rate = 0.1;
    c.max_depth = 6;
    c.min_samples_leaf = 1;
    c.subsample = 1.0;
    c.max_bins = 255;
    c.early_stopping_rounds = 0;
    c.categorical = NULL;
    c.reg_lambda = 1.0;
    c.reg_alpha = 0.0;
    c.gamma = 0.0;
    c.min_child_weight = 0.0;
    c.max_delta_step = 0.0;
    c.colsample_bytree = 1.0;
    c.colsample_bylevel = 1.0;
    c.growth_policy = ML_GBM_GROW_LEVEL;
    c.num_leaves = 31;
    c.n_threads = 0;
    c.dart = 0;
    c.dart_rate = 0.1;
    c.oblivious = 0;
    c.monotone_constraints = NULL;
    c.categorical_encoding = ML_GBM_CAT_NATIVE;
    c.cat_prior_weight = 1.0;
    c.goss = 0;
    c.goss_top_rate = 0.2;
    c.goss_other_rate = 0.1;
    c.efb = 0;
    c.efb_max_conflict_rate = 0.0;
    return c;
}

typedef struct {
    int n_estimators, max_depth, min_samples_leaf, max_bins;
    int early_stopping_rounds;
    double learning_rate, subsample;
    const int *categorical;
    double reg_lambda, reg_alpha, gamma, min_child_weight, max_delta_step;
    double colsample_bytree, colsample_bylevel;
    int growth_policy, num_leaves, n_threads;
    int dart; double dart_rate;
    int oblivious;
    const int *monotone_constraints;
    int categorical_encoding;
    double cat_prior_weight;
    int goss; double goss_top_rate, goss_other_rate;
    int efb; double efb_max_conflict_rate;
} Cfg;

static Cfg sanitize(const MlHistGbmConfig *in) {
    MlHistGbmConfig d = ml_hist_gbm_default_config();
    if (in) d = *in;
    Cfg c;
    memset(&c, 0, sizeof c);
    c.n_estimators = d.n_estimators > 0 ? d.n_estimators : 100;
    c.learning_rate = d.learning_rate > 0 ? d.learning_rate : 0.1;
    c.max_depth = d.max_depth == 0 ? 6 : (d.max_depth < 0 ? MAX_DEPTH_CAP
                                                           : d.max_depth);
    if (c.max_depth > MAX_DEPTH_CAP) c.max_depth = MAX_DEPTH_CAP;
    c.min_samples_leaf = d.min_samples_leaf > 0 ? d.min_samples_leaf : 1;
    c.subsample = (d.subsample > 0 && d.subsample <= 1.0) ? d.subsample : 1.0;
    c.max_bins = d.max_bins <= 0 ? 255 : d.max_bins;
    if (c.max_bins < 2) c.max_bins = 2;
    if (c.max_bins > MAX_BINS_CAP) c.max_bins = MAX_BINS_CAP;
    c.early_stopping_rounds = d.early_stopping_rounds > 0
                                  ? d.early_stopping_rounds : 0;
    c.categorical = d.categorical;
    c.reg_lambda = d.reg_lambda < 0 ? 1.0 : d.reg_lambda;
    c.reg_alpha = d.reg_alpha > 0 ? d.reg_alpha : 0.0;
    c.gamma = d.gamma > 0 ? d.gamma : 0.0;
    c.min_child_weight = d.min_child_weight > 0 ? d.min_child_weight : 0.0;
    c.max_delta_step = d.max_delta_step > 0 ? d.max_delta_step : 0.0;
    c.colsample_bytree = (d.colsample_bytree > 0 && d.colsample_bytree <= 1.0)
                             ? d.colsample_bytree : 1.0;
    c.colsample_bylevel = (d.colsample_bylevel > 0 &&
                           d.colsample_bylevel <= 1.0)
                              ? d.colsample_bylevel : 1.0;
    c.growth_policy = (d.growth_policy == ML_GBM_GROW_LEAF)
                          ? ML_GBM_GROW_LEAF : ML_GBM_GROW_LEVEL;
    c.num_leaves = d.num_leaves > 0 ? d.num_leaves : 31;
    c.n_threads = resolve_threads(d.n_threads);
    c.dart = d.dart ? 1 : 0;
    c.dart_rate = (d.dart_rate > 0 && d.dart_rate < 1.0) ? d.dart_rate : 0.1;
    c.oblivious = d.oblivious ? 1 : 0;
    c.monotone_constraints = d.monotone_constraints;
    c.categorical_encoding = (d.categorical_encoding ==
                              ML_GBM_CAT_ORDERED_TARGET)
                                 ? ML_GBM_CAT_ORDERED_TARGET
                                 : ML_GBM_CAT_NATIVE;
    c.cat_prior_weight = d.cat_prior_weight > 0 ? d.cat_prior_weight : 1.0;
    c.goss = d.goss ? 1 : 0;
    c.goss_top_rate = (d.goss_top_rate > 0 && d.goss_top_rate < 1.0)
                          ? d.goss_top_rate : 0.2;
    c.goss_other_rate = (d.goss_other_rate > 0 && d.goss_other_rate < 1.0)
                            ? d.goss_other_rate : 0.1;
    if (c.goss) c.subsample = 1.0; /* GOSS replaces row subsampling */
    c.efb = d.efb ? 1 : 0;
    c.efb_max_conflict_rate = d.efb_max_conflict_rate > 0
                                  ? d.efb_max_conflict_rate : 0.0;
    return c;
}

/* ---------------- ordered target encoding ---------------- */
static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}
static void shuffle_int(int *a, int n, MlRng *rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = ml_rng_int(rng, i + 1);
        int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
    }
}

/* ---------------- GOSS row selection ---------------- */
typedef struct { double a; int i; } GradIdx;
static int cmp_gradidx_desc(const void *pa, const void *pb) {
    const GradIdx *x = pa, *y = pb;
    if (x->a != y->a) return x->a < y->a ? 1 : -1;
    return x->i - y->i;
}

int ml_goss_sample(const double *grad, int n, double top_rate,
                   double other_rate, MlRng *rng,
                   int *idx_out, double *weight_out) {
    if (!grad || !idx_out || !weight_out || n <= 0) return -1;
    if (!(top_rate > 0 && top_rate < 1.0)) top_rate = 0.2;
    if (!(other_rate > 0 && other_rate < 1.0)) other_rate = 0.1;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 13579); rng = &local_rng; }
    if (top_rate + other_rate >= 1.0) {
        for (int i = 0; i < n; i++) { idx_out[i] = i; weight_out[i] = 1.0; }
        return n;
    }
    GradIdx *order = malloc((size_t)n * sizeof(GradIdx));
    if (!order) return -1;
    for (int i = 0; i < n; i++) {
        double a = fabs(grad[i]);
        order[i].a = isnan(a) ? 0.0 : a;
        order[i].i = i;
    }
    int top_n = (int)ceil(top_rate * n);
    /* quickselect: partition so the first top_n are the largest
     * |grad| (unordered). A full sort per tree costs more than the
     * histogram work GOSS saves (measured: slower than full-data
     * training at 100k rows); selection is O(n) expected. */
    if (top_n > 0 && top_n < n) {
        int lo = 0, hi = n - 1, kth = top_n - 1;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            /* median-of-three pivot into order[hi] */
            if (cmp_gradidx_desc(&order[mid], &order[lo]) < 0) {
                GradIdx t = order[lo]; order[lo] = order[mid]; order[mid] = t;
            }
            if (cmp_gradidx_desc(&order[hi], &order[lo]) < 0) {
                GradIdx t = order[lo]; order[lo] = order[hi]; order[hi] = t;
            }
            if (cmp_gradidx_desc(&order[hi], &order[mid]) < 0) {
                GradIdx t = order[mid]; order[mid] = order[hi]; order[hi] = t;
            }
            GradIdx pivot = order[mid];
            order[mid] = order[hi]; order[hi] = pivot;
            int store = lo;
            for (int i = lo; i < hi; i++) {
                if (cmp_gradidx_desc(&order[i], &pivot) < 0) {
                    GradIdx t = order[store]; order[store] = order[i];
                    order[i] = t; store++;
                }
            }
            order[hi] = order[store]; order[store] = pivot;
            if (store == kth) break;
            if (store < kth) lo = store + 1;
            else hi = store - 1;
        }
    }
    int other_n = (int)ceil(other_rate * n);
    if (top_n > n) top_n = n;
    if (other_n > n - top_n) other_n = n - top_n;
    int cnt = 0;
    for (int t = 0; t < top_n; t++) {
        idx_out[cnt] = order[t].i; weight_out[cnt] = 1.0; cnt++;
    }
    /* sample other_n of the remaining rows: partial Fisher-Yates on
     * the tail of the sorted order */
    int rest = n - top_n;
    for (int t = 0; t < other_n; t++) {
        int j = top_n + t + ml_rng_int(rng, rest - t);
        GradIdx tmp = order[top_n + t];
        order[top_n + t] = order[j]; order[j] = tmp;
    }
    double amplify = (1.0 - top_rate) / other_rate;
    for (int t = 0; t < other_n; t++) {
        idx_out[cnt] = order[top_n + t].i;
        weight_out[cnt] = amplify;
        cnt++;
    }
    free(order);
    return cnt;
}

int ml_ordered_target_encode(const int *codes, const double *y, int n,
                             double prior_weight, MlRng *rng, double *out) {
    if (!codes || !y || !out || n <= 0) return -1;
    if (prior_weight <= 0) prior_weight = 1.0;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 424242); rng = &local_rng; }
    double mean = 0;
    for (int i = 0; i < n; i++) mean += y[i];
    mean /= n;
    /* distinct codes, sorted, for O(log u) stat lookup */
    int *sorted = malloc((size_t)n * sizeof(int));
    int *perm = malloc((size_t)n * sizeof(int));
    if (!sorted || !perm) { free(sorted); free(perm); return -1; }
    memcpy(sorted, codes, (size_t)n * sizeof(int));
    qsort(sorted, (size_t)n, sizeof(int), cmp_int);
    int u = 0;
    for (int i = 0; i < n; i++)
        if (i == 0 || sorted[i] != sorted[i - 1]) sorted[u++] = sorted[i];
    double *sum = calloc((size_t)u, sizeof(double));
    int *cnt = calloc((size_t)u, sizeof(int));
    if (!sum || !cnt) {
        free(sorted); free(perm); free(sum); free(cnt); return -1;
    }
    for (int i = 0; i < n; i++) perm[i] = i;
    shuffle_int(perm, n, rng);
    for (int t = 0; t < n; t++) {
        int i = perm[t];
        int lo = 0, hi = u - 1, pos = 0;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (sorted[mid] == codes[i]) { pos = mid; break; }
            if (sorted[mid] < codes[i]) lo = mid + 1; else hi = mid - 1;
        }
        out[i] = (sum[pos] + prior_weight * mean) / (cnt[pos] + prior_weight);
        sum[pos] += y[i];
        cnt[pos]++;
    }
    free(sorted); free(perm); free(sum); free(cnt);
    return 0;
}

/* ---------------- binning ---------------- */
typedef struct {
    int d;
    int *categorical;              /* d */
    int *n_bins;                   /* d */
    int *n_thresh;                 /* d, numeric only */
    double *thresh;                /* d x (MAX_BINS_CAP-1) */
    int *n_codes;                  /* d, categorical only */
    int *codes;                    /* d x MAX_CAT_CODES */
} Binning;

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
typedef struct { int code, count; } CodeCount;
static int cmp_codecount_desc(const void *a, const void *b) {
    int x = ((const CodeCount *)a)->count, y = ((const CodeCount *)b)->count;
    return (y > x) - (y < x);
}

static void binning_free(Binning *b) {
    free(b->categorical); free(b->n_bins); free(b->n_thresh);
    free(b->thresh); free(b->n_codes); free(b->codes);
    memset(b, 0, sizeof *b);
}

static int binning_build(Binning *b, const double *X, int n, int d,
                         const Cfg *cfg) {
    memset(b, 0, sizeof *b);
    b->d = d;
    b->categorical = calloc((size_t)d, sizeof(int));
    b->n_bins = calloc((size_t)d, sizeof(int));
    b->n_thresh = calloc((size_t)d, sizeof(int));
    b->thresh = calloc((size_t)d * (MAX_BINS_CAP - 1), sizeof(double));
    b->n_codes = calloc((size_t)d, sizeof(int));
    b->codes = calloc((size_t)d * MAX_CAT_CODES, sizeof(int));
    double *col = malloc((size_t)n * sizeof(double));
    if (!b->categorical || !b->n_bins || !b->n_thresh || !b->thresh ||
        !b->n_codes || !b->codes || !col) {
        free(col); binning_free(b); return -1;
    }
    for (int j = 0; j < d; j++) {
        b->categorical[j] = (cfg->categorical && cfg->categorical[j]) ? 1 : 0;
        int m = 0;
        for (int i = 0; i < n; i++) {
            double v = X[(size_t)i * d + j];
            if (!isnan(v)) col[m++] = v;
        }
        if (b->categorical[j]) {
            size_t mm = m > 0 ? (size_t)m : 1;
            int *ic = malloc(mm * sizeof(int));
            if (!ic) { free(col); binning_free(b); return -1; }
            for (int i = 0; i < m; i++) ic[i] = (int)lround(col[i]);
            qsort(ic, (size_t)m, sizeof(int), cmp_int);
            CodeCount *cc = malloc(mm * sizeof(CodeCount));
            if (!cc) { free(ic); free(col); binning_free(b); return -1; }
            int u = 0;
            for (int i = 0; i < m; ) {
                int k = i;
                while (k < m && ic[k] == ic[i]) k++;
                cc[u].code = ic[i]; cc[u].count = k - i; u++;
                i = k;
            }
            free(ic);
            if (u > MAX_CAT_CODES)
                qsort(cc, (size_t)u, sizeof(CodeCount), cmp_codecount_desc);
            int keep = u < MAX_CAT_CODES ? u : MAX_CAT_CODES;
            b->n_codes[j] = keep;
            for (int i = 0; i < keep; i++)
                b->codes[(size_t)j * MAX_CAT_CODES + i] = cc[i].code;
            free(cc);
            b->n_bins[j] = keep + 1;
        } else {
            qsort(col, (size_t)m, sizeof(double), cmp_double);
            int u = 0;
            for (int i = 0; i < m; i++)
                if (i == 0 || col[i] != col[i - 1]) u++;
            double *th = &b->thresh[(size_t)j * (MAX_BINS_CAP - 1)];
            int nt = 0;
            if (u > 1 && u <= cfg->max_bins) {
                double prev = col[0];
                for (int i = 1; i < m; i++) {
                    if (col[i] != prev) {
                        th[nt++] = 0.5 * (prev + col[i]);
                        prev = col[i];
                    }
                }
            } else if (u > cfg->max_bins) {
                for (int k = 1; k < cfg->max_bins; k++) {
                    int idx = (int)((long long)k * m / cfg->max_bins);
                    if (idx >= m) idx = m - 1;
                    double t = col[idx];
                    if (nt == 0 || t > th[nt - 1]) th[nt++] = t;
                }
                while (nt > 0 && th[nt - 1] >= col[m - 1]) nt--;
            }
            b->n_thresh[j] = nt;
            b->n_bins[j] = nt + 1;
        }
    }
    free(col);
    return 0;
}

static int bin_of(const Binning *b, int j, double v) {
    if (isnan(v)) return MISSING_BIN;
    if (b->categorical[j]) {
        int code = (int)lround(v);
        const int *codes = &b->codes[(size_t)j * MAX_CAT_CODES];
        for (int i = 0; i < b->n_codes[j]; i++)
            if (codes[i] == code) return i;
        return b->n_codes[j];
    }
    const double *th = &b->thresh[(size_t)j * (MAX_BINS_CAP - 1)];
    int lo = 0, hi = b->n_thresh[j];
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (th[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* ---------------- regularised leaf / gain ---------------- */
static double leaf_value(const Cfg *cfg, double G, double H,
                         double lo, double hi) {
    double num = -G;
    if (cfg->reg_alpha > 0) {
        if (num > cfg->reg_alpha) num -= cfg->reg_alpha;
        else if (num < -cfg->reg_alpha) num += cfg->reg_alpha;
        else num = 0;
    }
    double w = num / (H + cfg->reg_lambda);
    if (cfg->max_delta_step > 0) {
        if (w > cfg->max_delta_step) w = cfg->max_delta_step;
        if (w < -cfg->max_delta_step) w = -cfg->max_delta_step;
    }
    if (w < lo) w = lo;
    if (w > hi) w = hi;
    return w;
}
/* Objective reduction from fitting one leaf with sums (G,H):
 * -(G w + 0.5 (H+lambda) w^2 + alpha |w|) at the optimal clipped w. */
static double leaf_score(const Cfg *cfg, double G, double H,
                         double lo, double hi) {
    double w = leaf_value(cfg, G, H, lo, hi);
    return -(G * w + 0.5 * (H + cfg->reg_lambda) * w * w +
             cfg->reg_alpha * fabs(w));
}

/* ---------------- histograms ---------------- */
typedef struct {
    double *g, *h;   /* d x MAX_BINS_CAP */
    int *c;          /* d x MAX_BINS_CAP */
    double *mg, *mh; /* d (missing aggregates) */
    int *mc;         /* d */
} Hist;

static int hist_alloc(Hist *hist, int d) {
    hist->g = calloc((size_t)d * MAX_BINS_CAP, sizeof(double));
    hist->h = calloc((size_t)d * MAX_BINS_CAP, sizeof(double));
    hist->c = calloc((size_t)d * MAX_BINS_CAP, sizeof(int));
    hist->mg = calloc((size_t)d, sizeof(double));
    hist->mh = calloc((size_t)d, sizeof(double));
    hist->mc = calloc((size_t)d, sizeof(int));
    return (hist->g && hist->h && hist->c && hist->mg && hist->mh && hist->mc)
               ? 0 : -1;
}
static void hist_free(Hist *hist) {
    free(hist->g); free(hist->h); free(hist->c);
    free(hist->mg); free(hist->mh); free(hist->mc);
    memset(hist, 0, sizeof *hist);
}

/* ---------------- tree building ---------------- */
typedef struct {
    int feature, missing_only, missing_go_left, is_categorical;
    int bin_thr;
    double gain;
    double llo, lhi, rlo, rhi; /* monotone output bounds per child */
} Split;

typedef struct {
    const unsigned short *bins;
    const double *g, *h;
    const Binning *binning;
    const Cfg *cfg;
    int d;
    Tree *tree;
    int oom;
    const int *feat_tree;                 /* d: allowed this tree */
    const int *feat_level;                /* (max_depth) x d, or NULL */
    Hist *block_hists;                    /* HIST_BLOCKS scratch, or NULL */
} BuildCtx;
#define HIST_BLOCKS 8
#define HIST_BLOCK_MIN_ROWS 50000

static int tree_new_node(Tree *t) {
    if (t->n_nodes == t->cap) {
        int ncap = t->cap ? t->cap * 2 : 16;
        Node *nn = realloc(t->nodes, (size_t)ncap * sizeof(Node));
        if (!nn) return -1;
        t->nodes = nn; t->cap = ncap;
    }
    int idx = t->n_nodes++;
    memset(&t->nodes[idx], 0, sizeof(Node));
    t->nodes[idx].left = t->nodes[idx].right = -1;
    t->nodes[idx].feature = -1;
    return idx;
}

/* Child output bounds for a split on feature j (monotone handling). */
static void child_bounds(const BuildCtx *ctx, int j, int is_cat,
                         double G, double H, double lo, double hi,
                         double *llo, double *lhi, double *rlo, double *rhi) {
    *llo = lo; *lhi = hi; *rlo = lo; *rhi = hi;
    if (is_cat || !ctx->cfg->monotone_constraints) return;
    int mono = ctx->cfg->monotone_constraints[j];
    if (mono == 0) return;
    double pv = leaf_value(ctx->cfg, G, H, lo, hi);
    if (mono > 0) {          /* increasing: left <= pv <= right */
        if (pv < *lhi) *lhi = pv;
        if (pv > *rlo) *rlo = pv;
    } else {                 /* decreasing */
        if (pv > *llo) *llo = pv;
        if (pv < *rhi) *rhi = pv;
    }
}

/* Evaluate one candidate; update *best. GL0/HL0/cL0 are the
 * non-missing left sums. Returns via best->gain (regularised
 * objective reduction, before gamma). */
static void consider(const BuildCtx *ctx, Split *best, int feature,
                     int missing_only, int is_cat, int bin_thr,
                     double GL0, double HL0, int cL0,
                     double Gtot, double Htot, int ctot,
                     double Gm, double Hm, int cm,
                     double lo, double hi, double parent_score) {
    const Cfg *cfg = ctx->cfg;
    double llo, lhi, rlo, rhi;
    child_bounds(ctx, feature, is_cat, Gtot, Htot, lo, hi,
                 &llo, &lhi, &rlo, &rhi);
    for (int dir = 0; dir < 2; dir++) {
        if (cm == 0 && dir == 1) break;
        if (missing_only && dir == 1) break;
        double GL, HL; int cL;
        if (missing_only) { GL = Gm; HL = Hm; cL = cm; }
        else if (dir == 0) { GL = GL0 + Gm; HL = HL0 + Hm; cL = cL0 + cm; }
        else { GL = GL0; HL = HL0; cL = cL0; }
        int cR = ctot - cL;
        if (cL < cfg->min_samples_leaf || cR < cfg->min_samples_leaf)
            continue;
        double HR = Htot - HL;
        if (HL < cfg->min_child_weight || HR < cfg->min_child_weight)
            continue;
        double gain = leaf_score(cfg, GL, HL, llo, lhi) +
                      leaf_score(cfg, Gtot - GL, HR, rlo, rhi) - parent_score;
        if (gain > best->gain) {
            best->feature = feature;
            best->missing_only = missing_only;
            best->missing_go_left = missing_only ? 1 : (dir == 0);
            best->is_categorical = is_cat;
            best->bin_thr = bin_thr;
            best->gain = gain;
            best->llo = llo; best->lhi = lhi;
            best->rlo = rlo; best->rhi = rhi;
        }
    }
}

typedef struct {
    int node_idx;
    int *idx; int cnt;
    int depth;
    double G, H, lo, hi;
    Hist hist;
    Split best;
    int has_best;
    int done; /* final leaf */
} LeafWork;

static void hist_zero(Hist *hist, int d) {
    size_t total = (size_t)d * MAX_BINS_CAP;
    memset(hist->g, 0, total * sizeof(double));
    memset(hist->h, 0, total * sizeof(double));
    memset(hist->c, 0, total * sizeof(int));
    memset(hist->mg, 0, (size_t)d * sizeof(double));
    memset(hist->mh, 0, (size_t)d * sizeof(double));
    memset(hist->mc, 0, (size_t)d * sizeof(int));
}

/* Scan rows idx[lo..hi) into hist (assumed zeroed), all allowed
 * features, row-major order. */
static void hist_scan(const BuildCtx *ctx, const int *idx, int lo, int hi,
                      Hist *hist) {
    int d = ctx->d;
    for (int i = lo; i < hi; i++) {
        int row = idx[i];
        double gi = ctx->g[row], hi_ = ctx->h[row];
        const unsigned short *brow = &ctx->bins[(size_t)row * d];
        for (int j = 0; j < d; j++) {
            if (!ctx->feat_tree[j]) continue;
            int bin = brow[j];
            if (bin == MISSING_BIN) {
                hist->mg[j] += gi; hist->mh[j] += hi_; hist->mc[j]++;
            } else {
                size_t o = (size_t)j * MAX_BINS_CAP + bin;
                hist->g[o] += gi; hist->h[o] += hi_; hist->c[o]++;
            }
        }
    }
}

static void build_hist(const BuildCtx *ctx, const int *idx, int cnt,
                       Hist *hist) {
    int d = ctx->d;
    hist_zero(hist, d);
    if (cnt < HIST_BLOCK_MIN_ROWS || !ctx->block_hists) {
        hist_scan(ctx, idx, 0, cnt, hist);
        return;
    }
    /* Fixed row-block decomposition (independent of thread count):
     * each block histogram is built in parallel, then reduced in
     * block order, so floating-point sums - and therefore splits -
     * are identical for any n_threads (dynamic,1 dispatch over the
     * fixed blocks is safe for the same reason, and balances P/E
     * hybrid cores; HIST_BLOCKS=8 caps this loop at 8-way parallel).
     * Row blocks keep the binned
     * matrix access sequential per thread, unlike feature-parallel
     * scans which stride through it. */
    int par = ctx->cfg->n_threads > 1;
#pragma omp parallel for schedule(dynamic,1) num_threads(ctx->cfg->n_threads) if(par)
    for (int b = 0; b < HIST_BLOCKS; b++) {
        int lo = (int)((long long)b * cnt / HIST_BLOCKS);
        int hi = (int)((long long)(b + 1) * cnt / HIST_BLOCKS);
        hist_zero(&ctx->block_hists[b], d);
        hist_scan(ctx, idx, lo, hi, &ctx->block_hists[b]);
    }
    /* reduction is d*256*HIST_BLOCKS adds - cheaper sequential
     * than another parallel region (spin-wait on quota-limited
     * containers costs more than the work) */
    for (int j = 0; j < d; j++) {
        size_t base = (size_t)j * MAX_BINS_CAP;
        for (int bin = 0; bin < MAX_BINS_CAP; bin++) {
            double g = 0, h = 0; int c = 0;
            for (int b = 0; b < HIST_BLOCKS; b++) {
                g += ctx->block_hists[b].g[base + bin];
                h += ctx->block_hists[b].h[base + bin];
                c += ctx->block_hists[b].c[base + bin];
            }
            hist->g[base + bin] = g;
            hist->h[base + bin] = h;
            hist->c[base + bin] = c;
        }
        double mg = 0, mh = 0; int mc = 0;
        for (int b = 0; b < HIST_BLOCKS; b++) {
            mg += ctx->block_hists[b].mg[j];
            mh += ctx->block_hists[b].mh[j];
            mc += ctx->block_hists[b].mc[j];
        }
        hist->mg[j] = mg; hist->mh[j] = mh; hist->mc[j] = mc;
    }
}

/* larger = parent - smaller (histogram subtraction) */
static void hist_subtract(const BuildCtx *ctx, const Hist *parent,
                          const Hist *smaller, Hist *out) {
    int d = ctx->d;
    int par = ctx->cfg->n_threads > 1 && d >= 64;
#pragma omp parallel for schedule(dynamic,4) num_threads(ctx->cfg->n_threads) if(par)
    for (int j = 0; j < d; j++) {
        size_t base = (size_t)j * MAX_BINS_CAP;
        for (int b = 0; b < MAX_BINS_CAP; b++) {
            out->g[base + b] = parent->g[base + b] - smaller->g[base + b];
            out->h[base + b] = parent->h[base + b] - smaller->h[base + b];
            out->c[base + b] = parent->c[base + b] - smaller->c[base + b];
        }
        out->mg[j] = parent->mg[j] - smaller->mg[j];
        out->mh[j] = parent->mh[j] - smaller->mh[j];
        out->mc[j] = parent->mc[j] - smaller->mc[j];
    }
}

static void find_best(const BuildCtx *ctx, LeafWork *leaf) {
    leaf->has_best = 0;
    memset(&leaf->best, 0, sizeof leaf->best);
    leaf->best.feature = -1;
    leaf->best.gain = MIN_GAIN;
    if (leaf->depth >= ctx->cfg->max_depth) return;
    if (leaf->cnt < 2 * ctx->cfg->min_samples_leaf) return;
    int d = ctx->d;
    double parent_score = leaf_score(ctx->cfg, leaf->G, leaf->H,
                                     leaf->lo, leaf->hi);
    Split *per_feat = calloc((size_t)d, sizeof(Split));
    if (!per_feat) { ((BuildCtx *)ctx)->oom = 1; return; }
    int par = ctx->cfg->n_threads > 1 && d >= 64;
#pragma omp parallel for schedule(dynamic,1) num_threads(ctx->cfg->n_threads) if(par)
    for (int j = 0; j < d; j++) {
        Split *best = &per_feat[j];
        best->feature = -1; best->gain = MIN_GAIN;
        if (!ctx->feat_tree[j]) continue;
        if (ctx->feat_level &&
            !ctx->feat_level[(size_t)leaf->depth * d + j]) continue;
        const Binning *b = ctx->binning;
        const Hist *hist = &leaf->hist;
        double Gm = hist->mg[j], Hm = hist->mh[j];
        int cm = hist->mc[j];
        if (cm > 0 && cm < leaf->cnt)
            consider(ctx, best, j, 1, b->categorical[j], -1,
                     0, 0, 0, leaf->G, leaf->H, leaf->cnt, Gm, Hm, cm,
                     leaf->lo, leaf->hi, parent_score);
        size_t base = (size_t)j * MAX_BINS_CAP;
        if (b->categorical[j]) {
            for (int bin = 0; bin < b->n_codes[j]; bin++) {
                if (hist->c[base + bin] == 0) continue;
                consider(ctx, best, j, 0, 1, bin,
                         hist->g[base + bin], hist->h[base + bin],
                         hist->c[base + bin], leaf->G, leaf->H, leaf->cnt,
                         Gm, Hm, cm, leaf->lo, leaf->hi, parent_score);
            }
        } else {
            double GL = 0, HL = 0; int cL = 0;
            for (int bin = 0; bin + 1 < b->n_bins[j]; bin++) {
                GL += hist->g[base + bin];
                HL += hist->h[base + bin];
                cL += hist->c[base + bin];
                if (cL == 0) continue;
                consider(ctx, best, j, 0, 0, bin, GL, HL, cL,
                         leaf->G, leaf->H, leaf->cnt, Gm, Hm, cm,
                         leaf->lo, leaf->hi, parent_score);
            }
        }
    }
    /* deterministic merge: max gain, ties to the lower feature */
    for (int j = 0; j < d; j++)
        if (per_feat[j].feature >= 0 && per_feat[j].gain > leaf->best.gain)
            leaf->best = per_feat[j];
    free(per_feat);
    if (leaf->best.feature >= 0 && leaf->best.gain > ctx->cfg->gamma)
        leaf->has_best = 1;
}

static int split_goes_left(const BuildCtx *ctx, const Split *sp, int row) {
    int bin = ctx->bins[(size_t)row * ctx->d + sp->feature];
    if (sp->missing_only) return bin == MISSING_BIN;
    if (bin == MISSING_BIN) return sp->missing_go_left;
    if (sp->is_categorical) return bin == sp->bin_thr;
    return bin <= sp->bin_thr;
}

static void fill_internal_node(const BuildCtx *ctx, int node_idx,
                               const Split *sp, int left, int right) {
    Node *nd = &ctx->tree->nodes[node_idx];
    nd->is_leaf = 0;
    nd->feature = sp->feature;
    nd->left = left; nd->right = right;
    nd->missing_only = sp->missing_only;
    nd->missing_go_left = sp->missing_go_left;
    nd->is_categorical = sp->is_categorical;
    nd->gain = sp->gain;
    if (sp->is_categorical && !sp->missing_only)
        nd->cat_code = ctx->binning->codes[(size_t)sp->feature *
                                           MAX_CAT_CODES + sp->bin_thr];
    if (!sp->is_categorical && !sp->missing_only)
        nd->threshold = ctx->binning->thresh[(size_t)sp->feature *
                                             (MAX_BINS_CAP - 1) + sp->bin_thr];
}

/* Split leaves[pos]; appends the two children to the leaves array
 * (children replace the parent slot + one append). Returns 0 ok. */
static int split_leaf(BuildCtx *ctx, LeafWork **leaves_p, int *n_leaves_p,
                      int *cap_p, int pos) {
    LeafWork *leaves = *leaves_p;
    LeafWork parent = leaves[pos]; /* shallow copy; owns idx/hist */
    Split sp = parent.best;
    int *lidx = malloc((size_t)(parent.cnt > 0 ? parent.cnt : 1) * sizeof(int));
    int *ridx = malloc((size_t)(parent.cnt > 0 ? parent.cnt : 1) * sizeof(int));
    if (!lidx || !ridx) { free(lidx); free(ridx); ctx->oom = 1; return -1; }
    int nl = 0, nr = 0;
    double GL = 0, HL = 0;
    for (int i = 0; i < parent.cnt; i++) {
        int row = parent.idx[i];
        if (split_goes_left(ctx, &sp, row)) {
            lidx[nl++] = row; GL += ctx->g[row]; HL += ctx->h[row];
        } else ridx[nr++] = row;
    }
    int left_node = tree_new_node(ctx->tree);
    int right_node = tree_new_node(ctx->tree);
    if (left_node < 0 || right_node < 0) {
        free(lidx); free(ridx); ctx->oom = 1; return -1;
    }
    fill_internal_node(ctx, parent.node_idx, &sp, left_node, right_node);

    LeafWork L, R;
    memset(&L, 0, sizeof L); memset(&R, 0, sizeof R);
    L.node_idx = left_node; L.idx = lidx; L.cnt = nl;
    L.depth = parent.depth + 1; L.G = GL; L.H = HL;
    L.lo = sp.llo; L.hi = sp.lhi;
    R.node_idx = right_node; R.idx = ridx; R.cnt = nr;
    R.depth = parent.depth + 1; R.G = parent.G - GL; R.H = parent.H - HL;
    R.lo = sp.rlo; R.hi = sp.rhi;
    if (hist_alloc(&L.hist, ctx->d) != 0 || hist_alloc(&R.hist, ctx->d) != 0) {
        hist_free(&L.hist); hist_free(&R.hist);
        free(lidx); free(ridx); ctx->oom = 1; return -1;
    }
    /* histogram subtraction: scan the smaller child only */
    if (nl <= nr) {
        build_hist(ctx, lidx, nl, &L.hist);
        hist_subtract(ctx, &parent.hist, &L.hist, &R.hist);
    } else {
        build_hist(ctx, ridx, nr, &R.hist);
        hist_subtract(ctx, &parent.hist, &R.hist, &L.hist);
    }
    find_best(ctx, &L);
    find_best(ctx, &R);
    free(parent.idx);
    hist_free(&parent.hist);
    if (*n_leaves_p == *cap_p) {
        int ncap = *cap_p ? *cap_p * 2 : 16;
        LeafWork *nn = realloc(leaves, (size_t)ncap * sizeof(LeafWork));
        if (!nn) {
            hist_free(&L.hist); hist_free(&R.hist);
            free(lidx); free(ridx); ctx->oom = 1; return -1;
        }
        leaves = nn; *leaves_p = nn; *cap_p = ncap;
    }
    leaves[pos] = L;
    leaves[(*n_leaves_p)++] = R;
    return 0;
}

static void finalize_leaves(const BuildCtx *ctx, LeafWork *leaves,
                            int n_leaves) {
    for (int i = 0; i < n_leaves; i++) {
        Node *nd = &ctx->tree->nodes[leaves[i].node_idx];
        nd->is_leaf = 1;
        nd->value = leaves[i].cnt > 0
                        ? leaf_value(ctx->cfg, leaves[i].G, leaves[i].H,
                                     leaves[i].lo, leaves[i].hi)
                        : leaf_value(ctx->cfg, 0, 0, leaves[i].lo,
                                     leaves[i].hi);
        free(leaves[i].idx);
        hist_free(&leaves[i].hist);
    }
    free(leaves);
}

/* Oblivious growth: one shared split per level. */
static int build_oblivious(BuildCtx *ctx, LeafWork *leaves, int n_leaves,
                           int cap) {
    int max_depth = ctx->cfg->max_depth;
    if (max_depth > OBLIVIOUS_MAX_DEPTH) max_depth = OBLIVIOUS_MAX_DEPTH;
    for (int depth = 0; depth < max_depth; depth++) {
        /* search shared candidate maximising total gain */
        Split best; memset(&best, 0, sizeof best);
        best.feature = -1; best.gain = MIN_GAIN;
        for (int j = 0; j < ctx->d; j++) {
            if (!ctx->feat_tree[j]) continue;
            if (ctx->feat_level && !ctx->feat_level[(size_t)depth * ctx->d + j])
                continue;
            const Binning *b = ctx->binning;
            int is_cat = b->categorical[j];
            int n_cand = is_cat ? b->n_codes[j] : b->n_bins[j] - 1;
            for (int cand = -1; cand < n_cand; cand++) {
                int missing_only = (cand < 0);
                if (missing_only) {
                    int any_missing = 0;
                    for (int i = 0; i < n_leaves; i++)
                        if (leaves[i].hist.mc[j] > 0 &&
                            leaves[i].hist.mc[j] < leaves[i].cnt)
                            any_missing = 1;
                    if (!any_missing) continue;
                }
                for (int dir = 0; dir < 2; dir++) {
                    if (missing_only && dir == 1) break;
                    double total_gain = 0;
                    int valid = 1, any_split = 0;
                    Split proto; memset(&proto, 0, sizeof proto);
                    for (int i = 0; i < n_leaves && valid; i++) {
                        LeafWork *leaf = &leaves[i];
                        const Hist *hist = &leaf->hist;
                        size_t base = (size_t)j * MAX_BINS_CAP;
                        double GL0 = 0, HL0 = 0; int cL0 = 0;
                        if (!missing_only) {
                            if (is_cat) {
                                GL0 = hist->g[base + cand];
                                HL0 = hist->h[base + cand];
                                cL0 = hist->c[base + cand];
                            } else {
                                for (int bin = 0; bin <= cand; bin++) {
                                    GL0 += hist->g[base + bin];
                                    HL0 += hist->h[base + bin];
                                    cL0 += hist->c[base + bin];
                                }
                            }
                        }
                        double Gm = hist->mg[j], Hm = hist->mh[j];
                        int cm = hist->mc[j];
                        double GL, HL; int cL;
                        if (missing_only) { GL = Gm; HL = Hm; cL = cm; }
                        else if (dir == 0) {
                            GL = GL0 + Gm; HL = HL0 + Hm; cL = cL0 + cm;
                        } else { GL = GL0; HL = HL0; cL = cL0; }
                        int cR = leaf->cnt - cL;
                        double HR = leaf->H - HL;
                        if (cL > 0 && cL < ctx->cfg->min_samples_leaf)
                            valid = 0;
                        if (cR > 0 && cR < ctx->cfg->min_samples_leaf)
                            valid = 0;
                        if (cL > 0 && HL < ctx->cfg->min_child_weight)
                            valid = 0;
                        if (cR > 0 && HR < ctx->cfg->min_child_weight)
                            valid = 0;
                        if (!valid) break;
                        if (cL == 0 || cR == 0) continue; /* gain 0 here */
                        any_split = 1;
                        double llo, lhi, rlo, rhi;
                        child_bounds(ctx, j, is_cat, leaf->G, leaf->H,
                                     leaf->lo, leaf->hi, &llo, &lhi,
                                     &rlo, &rhi);
                        total_gain +=
                            leaf_score(ctx->cfg, GL, HL, llo, lhi) +
                            leaf_score(ctx->cfg, leaf->G - GL, HR, rlo, rhi) -
                            leaf_score(ctx->cfg, leaf->G, leaf->H,
                                       leaf->lo, leaf->hi);
                        proto.llo = llo; proto.lhi = lhi;
                        proto.rlo = rlo; proto.rhi = rhi;
                    }
                    if (valid && any_split && total_gain > best.gain) {
                        best = proto;
                        best.feature = j;
                        best.missing_only = missing_only;
                        best.missing_go_left = missing_only ? 1 : (dir == 0);
                        best.is_categorical = is_cat;
                        best.bin_thr = cand;
                        best.gain = total_gain;
                    }
                }
            }
        }
        if (best.feature < 0 || best.gain <= ctx->cfg->gamma) break;
        /* apply the shared split to every leaf at this depth.
         * Bounds are recomputed per leaf inside split_leaf via
         * best.llo etc. only for the last leaf, so recompute here:
         * store per-leaf bounds in each leaf's best before splitting. */
        int cur = n_leaves;
        for (int i = 0; i < cur; i++) {
            double llo, lhi, rlo, rhi;
            child_bounds(ctx, best.feature, best.is_categorical,
                         leaves[i].G, leaves[i].H, leaves[i].lo, leaves[i].hi,
                         &llo, &lhi, &rlo, &rhi);
            leaves[i].best = best;
            leaves[i].best.llo = llo; leaves[i].best.lhi = lhi;
            leaves[i].best.rlo = rlo; leaves[i].best.rhi = rhi;
            leaves[i].best.gain = best.gain / cur;
            leaves[i].has_best = 1;
        }
        /* split in reverse order so appends do not disturb positions */
        for (int i = cur - 1; i >= 0; i--) {
            /* split_leaf replaces slot i and appends; but appended
             * children of earlier splits sit after cur, untouched. */
            if (split_leaf(ctx, &leaves, &n_leaves, &cap, i) != 0) {
                /* free remaining work */
                for (int t = 0; t < n_leaves; t++) {
                    free(leaves[t].idx); hist_free(&leaves[t].hist);
                }
                free(leaves);
                return -1;
            }
        }
    }
    finalize_leaves(ctx, leaves, n_leaves);
    return 0;
}

static int fit_tree(Tree *tree, const unsigned short *bins,
                    const double *g, const double *h, int *idx, int cnt,
                    const Binning *binning, const Cfg *cfg, int d,
                    const int *feat_tree, const int *feat_level) {
    memset(tree, 0, sizeof *tree);
    BuildCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.bins = bins; ctx.g = g; ctx.h = h; ctx.binning = binning;
    ctx.cfg = cfg; ctx.d = d; ctx.tree = tree; ctx.oom = 0;
    ctx.feat_tree = feat_tree; ctx.feat_level = feat_level;
    Hist block_hists[HIST_BLOCKS];
    memset(block_hists, 0, sizeof block_hists);
    ctx.block_hists = NULL;
    if (cnt >= HIST_BLOCK_MIN_ROWS) {
        int ok = 1;
        for (int b = 0; b < HIST_BLOCKS; b++)
            if (hist_alloc(&block_hists[b], d) != 0) ok = 0;
        if (ok) ctx.block_hists = block_hists;
    }
    int root = tree_new_node(tree);
    if (root < 0) {
        for (int b = 0; b < HIST_BLOCKS; b++) hist_free(&block_hists[b]);
        return -1;
    }
    int cap = 16, n_leaves = 1;
    LeafWork *leaves = malloc((size_t)cap * sizeof(LeafWork));
    int *root_idx = malloc((size_t)(cnt > 0 ? cnt : 1) * sizeof(int));
    if (!leaves || !root_idx) { free(leaves); free(root_idx); goto fail; }
    memcpy(root_idx, idx, (size_t)cnt * sizeof(int));
    memset(&leaves[0], 0, sizeof(LeafWork));
    leaves[0].node_idx = root;
    leaves[0].idx = root_idx;
    leaves[0].cnt = cnt;
    leaves[0].depth = 0;
    leaves[0].lo = -1e300; leaves[0].hi = 1e300;
    for (int i = 0; i < cnt; i++) {
        leaves[0].G += g[idx[i]];
        leaves[0].H += h[idx[i]];
    }
    if (hist_alloc(&leaves[0].hist, d) != 0) {
        free(leaves[0].idx); free(leaves); goto fail;
    }
    build_hist(&ctx, root_idx, cnt, &leaves[0].hist);
    find_best(&ctx, &leaves[0]);
    if (ctx.oom) {
        free(leaves[0].idx); hist_free(&leaves[0].hist); free(leaves);
        goto fail;
    }
    if (cfg->oblivious) {
        if (build_oblivious(&ctx, leaves, n_leaves, cap) != 0) goto fail;
        for (int b = 0; b < HIST_BLOCKS; b++) hist_free(&block_hists[b]);
        return 0;
    }
    if (cfg->growth_policy == ML_GBM_GROW_LEAF) {
        while (n_leaves < cfg->num_leaves) {
            int pos = -1; double best_gain = 0;
            for (int i = 0; i < n_leaves; i++)
                if (leaves[i].has_best && leaves[i].best.gain > best_gain) {
                    best_gain = leaves[i].best.gain; pos = i;
                }
            if (pos < 0) break;
            if (split_leaf(&ctx, &leaves, &n_leaves, &cap, pos) != 0) {
                for (int t = 0; t < n_leaves; t++) {
                    free(leaves[t].idx); hist_free(&leaves[t].hist);
                }
                free(leaves); goto fail;
            }
        }
    } else {
        for (int depth = 0; depth < cfg->max_depth; depth++) {
            int cur = n_leaves, split_any = 0;
            for (int i = cur - 1; i >= 0; i--) {
                if (leaves[i].depth != depth || !leaves[i].has_best) continue;
                if (split_leaf(&ctx, &leaves, &n_leaves, &cap, i) != 0) {
                    for (int t = 0; t < n_leaves; t++) {
                        free(leaves[t].idx); hist_free(&leaves[t].hist);
                    }
                    free(leaves); goto fail;
                }
                split_any = 1;
            }
            if (!split_any) break;
        }
    }
    finalize_leaves(&ctx, leaves, n_leaves);
    for (int b = 0; b < HIST_BLOCKS; b++) hist_free(&block_hists[b]);
    return 0;
fail:
    for (int b = 0; b < HIST_BLOCKS; b++) hist_free(&block_hists[b]);
    free(tree->nodes);
    memset(tree, 0, sizeof *tree);
    return -1;
}

static double tree_predict_row(const Tree *t, const double *x) {
    int idx = 0;
    for (;;) {
        const Node *nd = &t->nodes[idx];
        if (nd->is_leaf) return nd->value;
        double v = x[nd->feature];
        int go_left;
        if (nd->missing_only) go_left = isnan(v);
        else if (isnan(v)) go_left = nd->missing_go_left;
        else if (nd->is_categorical) go_left = ((int)lround(v) == nd->cat_code);
        else go_left = (v <= nd->threshold);
        idx = go_left ? nd->left : nd->right;
    }
}

/* ---------------- model helpers ---------------- */
static void model_free_trees(MlHistGbm *m, int from) {
    for (int i = from; i < m->n_trees; i++) free(m->trees[i].nodes);
    if (from < m->n_trees) m->n_trees = from;
}

void ml_hist_gbm_free(MlHistGbm *m) {
    if (!m) return;
    model_free_trees(m, 0);
    free(m->trees); free(m->tree_weights); free(m->init_logits);
    free(m->categorical); free(m->n_bins);
    free(m->cat_codes); free(m->cat_n_codes);
    free(m->cat_enc); free(m->cat_prior);
    ml_efb_free(m->efb);
    free(m);
}

int ml_hist_gbm_best_iteration(const MlHistGbm *m) {
    return m ? m->best_iteration : 0;
}
int ml_hist_gbm_n_bundled_features(const MlHistGbm *m) {
    return m ? m->d : 0;
}
int ml_hist_gbm_n_classes(const MlHistGbm *m) {
    return m ? m->classes : 0;
}
int ml_hist_gbm_n_trees(const MlHistGbm *m) {
    return m ? m->n_trees : 0;
}
int ml_hist_gbm_tree_leaves(const MlHistGbm *m, int t) {
    if (!m || t < 0 || t >= m->n_trees) return -1;
    int leaves = 0;
    for (int i = 0; i < m->trees[t].n_nodes; i++)
        if (m->trees[t].nodes[i].is_leaf) leaves++;
    return leaves;
}
int ml_hist_gbm_n_splits(const MlHistGbm *m) {
    if (!m) return 0;
    int splits = 0;
    for (int t = 0; t < m->n_trees; t++)
        for (int i = 0; i < m->trees[t].n_nodes; i++)
            if (!m->trees[t].nodes[i].is_leaf) splits++;
    return splits;
}

void ml_hist_gbm_feature_importance(const MlHistGbm *m, double *out) {
    if (!m || !out) return;
    /* out has d_orig entries; with EFB a bundle's gain is split
     * equally among its members (attribution convention). */
    for (int j = 0; j < m->d_orig; j++) out[j] = 0;
    double *bundled = calloc((size_t)m->d, sizeof(double));
    if (!bundled) return;
    double total = 0;
    for (int t = 0; t < m->n_trees; t++) {
        double w = m->tree_weights ? m->tree_weights[t] : 1.0;
        for (int i = 0; i < m->trees[t].n_nodes; i++) {
            const Node *nd = &m->trees[t].nodes[i];
            if (!nd->is_leaf && nd->feature >= 0) {
                bundled[nd->feature] += w * nd->gain;
                total += w * nd->gain;
            }
        }
    }
    if (total > 0) {
        if (!m->efb) {
            for (int j = 0; j < m->d; j++) out[j] = bundled[j] / total;
        } else {
            for (int j = 0; j < m->d_orig; j++) {
                int b = m->efb->bundle_of[j];
                out[j] = bundled[b] / total / m->efb->bundle_size[b];
            }
        }
    }
    free(bundled);
}

/* Replace categorical codes with ordered-encoding predict values.
 * row_out must hold d_orig doubles; x is not modified. */
static void encode_row(const MlHistGbm *m, const double *x, double *row_out) {
    memcpy(row_out, x, (size_t)m->d_orig * sizeof(double));
    if (!m->cat_encoding) return;
    for (int j = 0; j < m->d_orig; j++) {
        if (!m->categorical[j] || isnan(x[j])) continue;
        int code = (int)lround(x[j]);
        double v = m->cat_prior[j];
        const int *codes = &m->cat_codes[(size_t)j * MAX_CAT_CODES];
        for (int i = 0; i < m->cat_n_codes[j]; i++)
            if (codes[i] == code) {
                v = m->cat_enc[(size_t)j * MAX_CAT_CODES + i];
                break;
            }
        row_out[j] = v;
    }
}

static void raw_scores(const MlHistGbm *m, const double *X, int n,
                       double *out) {
    int K = m->trees_per_round;
    int par = n > 4096;
#pragma omp parallel if(par)
    {
        double *enc = malloc((size_t)m->d_orig * sizeof(double));
        double *row = malloc((size_t)m->d * sizeof(double));
#pragma omp for schedule(dynamic,64)
        for (int i = 0; i < n; i++) {
            encode_row(m, &X[(size_t)i * m->d_orig], enc);
            if (m->efb) ml_efb_transform(m->efb, enc, 1, row);
            else memcpy(row, enc, (size_t)m->d * sizeof(double));
            for (int k = 0; k < K; k++)
                out[(size_t)i * K + k] =
                    m->is_classifier ? m->init_logits[k] : m->init;
            for (int t = 0; t < m->n_trees; t++) {
                double w = m->tree_weights ? m->tree_weights[t] : 1.0;
                out[(size_t)i * K + (t % K)] +=
                    m->lr * w * tree_predict_row(&m->trees[t], row);
            }
        }
        free(enc); free(row);
    }
}

void ml_hist_gbm_predict_proba(const MlHistGbm *m, const double *X, int n,
                               double *proba) {
    if (!m || !X || !proba || n <= 0 || !m->is_classifier) return;
    int K = m->classes;
    raw_scores(m, X, n, proba);
    for (int i = 0; i < n; i++) {
        double *row = &proba[(size_t)i * K];
        double mx = row[0];
        for (int k = 1; k < K; k++) if (row[k] > mx) mx = row[k];
        double s = 0;
        for (int k = 0; k < K; k++) { row[k] = exp(row[k] - mx); s += row[k]; }
        for (int k = 0; k < K; k++) row[k] /= s;
    }
}

void ml_hist_gbm_predict_class(const MlHistGbm *m, const double *X, int n,
                               int *out) {
    if (!m || !X || !out || n <= 0) return;
    if (!m->is_classifier) {
        double *tmp = malloc((size_t)n * sizeof(double));
        if (!tmp) return;
        raw_scores(m, X, n, tmp);
        for (int i = 0; i < n; i++) out[i] = (int)lround(tmp[i]);
        free(tmp);
        return;
    }
    int K = m->classes;
    double *logits = malloc((size_t)n * K * sizeof(double));
    if (!logits) return;
    raw_scores(m, X, n, logits);
    for (int i = 0; i < n; i++) {
        int best = 0;
        for (int k = 1; k < K; k++)
            if (logits[(size_t)i * K + k] > logits[(size_t)i * K + best])
                best = k;
        out[i] = best;
    }
    free(logits);
}

void ml_hist_gbm_predict(const MlHistGbm *m, const double *X, int n,
                         double *out) {
    if (!m || !X || !out || n <= 0) return;
    if (m->is_classifier) {
        int *cls = malloc((size_t)n * sizeof(int));
        if (!cls) return;
        ml_hist_gbm_predict_class(m, X, n, cls);
        for (int i = 0; i < n; i++) out[i] = cls[i];
        free(cls);
        return;
    }
    raw_scores(m, X, n, out);
}

/* ---------------- fitting ---------------- */
/* Draw a feature mask: keep ceil(frac*d) features (at least 1). */
static void draw_feature_mask(int *mask, int d, double frac, MlRng *rng,
                              int *scratch) {
    if (frac >= 1.0) {
        for (int j = 0; j < d; j++) mask[j] = 1;
        return;
    }
    int keep = (int)ceil(frac * d);
    if (keep < 1) keep = 1;
    if (keep > d) keep = d;
    for (int j = 0; j < d; j++) { scratch[j] = j; mask[j] = 0; }
    shuffle_int(scratch, d, rng);
    for (int i = 0; i < keep; i++) mask[scratch[i]] = 1;
}

static MlHistGbm *fit_core(const double *X, const double *y_reg,
                           const int *y_cls, int n, int d, int classes,
                           const MlHistGbmConfig *cfg_in,
                           const double *X_val, const double *y_val_reg,
                           const int *y_val_cls, int n_val, MlRng *rng) {
    if (!X || n <= 0 || d <= 0) return NULL;
    int is_clf = (y_cls != NULL);
    if (is_clf && classes < 2) return NULL;
    if (!is_clf && !y_reg) return NULL;
    Cfg cfg = sanitize(cfg_in);
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 12345); rng = &local_rng; }
    int K = is_clf ? classes : 1;
    int has_val = (X_val && n_val > 0 &&
                   (is_clf ? (y_val_cls != NULL) : (y_val_reg != NULL)));
    int early = (cfg.early_stopping_rounds > 0 && has_val);
    int use_enc = cfg.categorical_encoding == ML_GBM_CAT_ORDERED_TARGET &&
                  cfg.categorical && (!is_clf || classes == 2);

    MlHistGbm *m = calloc(1, sizeof(MlHistGbm));
    double *Xw = NULL, *Xvw = NULL;   /* working (encoded) copies */
    double *Xb = NULL, *Xvb = NULL;   /* EFB-bundled copies */
    int *cat_b = NULL, *mono_b = NULL; /* bundled cat/mono flags */
    double *goss_w = NULL;
    int *cat_bin = NULL;              /* categorical flags for binning */
    Binning binning; memset(&binning, 0, sizeof binning);
    unsigned short *bins = NULL;
    double *F = NULL, *Fv = NULL, *g = NULL, *h = NULL;
    int *order = NULL, *idx = NULL;
    int *feat_tree = NULL, *feat_level = NULL, *scratch = NULL;
    if (!m) return NULL;
    m->is_classifier = is_clf;
    m->d = d; m->d_orig = d; m->classes = K; m->lr = cfg.learning_rate;
    m->trees_per_round = K;
    m->categorical = calloc((size_t)d, sizeof(int));
    if (!m->categorical) goto oom;
    for (int j = 0; j < d; j++)
        m->categorical[j] = (cfg.categorical && cfg.categorical[j]) ? 1 : 0;

    const double *Xtrain = X, *Xval = X_val;
    if (use_enc) {
        /* target for encoding: y (regressor) or 0/1 label (binary) */
        double *target = malloc((size_t)n * sizeof(double));
        Xw = malloc((size_t)n * d * sizeof(double));
        cat_bin = malloc((size_t)d * sizeof(int));
        m->cat_codes = calloc((size_t)d * MAX_CAT_CODES, sizeof(int));
        m->cat_n_codes = calloc((size_t)d, sizeof(int));
        m->cat_enc = calloc((size_t)d * MAX_CAT_CODES, sizeof(double));
        m->cat_prior = calloc((size_t)d, sizeof(double));
        if (!target || !Xw || !cat_bin || !m->cat_codes || !m->cat_n_codes ||
            !m->cat_enc || !m->cat_prior) {
            free(target); goto oom;
        }
        for (int i = 0; i < n; i++)
            target[i] = is_clf ? (double)y_cls[i] : y_reg[i];
        memcpy(Xw, X, (size_t)n * d * sizeof(double));
        memcpy(cat_bin, m->categorical, (size_t)d * sizeof(int));
        double prior = 0;
        for (int i = 0; i < n; i++) prior += target[i];
        prior /= n;
        for (int j = 0; j < d; j++) {
            if (!m->categorical[j]) continue;
            cat_bin[j] = 0; /* encoded feature is numeric for binning */
            m->cat_prior[j] = prior;
            /* present rows */
            int *codes = malloc((size_t)n * sizeof(int));
            double *tgt = malloc((size_t)n * sizeof(double));
            int *rows = malloc((size_t)n * sizeof(int));
            double *enc = malloc((size_t)n * sizeof(double));
            if (!codes || !tgt || !rows || !enc) {
                free(codes); free(tgt); free(rows); free(enc);
                free(target); goto oom;
            }
            int mp = 0;
            for (int i = 0; i < n; i++) {
                double v = X[(size_t)i * d + j];
                if (isnan(v)) continue;
                codes[mp] = (int)lround(v);
                tgt[mp] = target[i];
                rows[mp] = i;
                mp++;
            }
            if (mp > 0) {
                if (ml_ordered_target_encode(codes, tgt, mp,
                                             cfg.cat_prior_weight, rng,
                                             enc) != 0) {
                    free(codes); free(tgt); free(rows); free(enc);
                    free(target); goto oom;
                }
                for (int t = 0; t < mp; t++)
                    Xw[(size_t)rows[t] * d + j] = enc[t];
                /* predict map: full-training smoothed means, top codes */
                int *sorted = malloc((size_t)mp * sizeof(int));
                if (!sorted) {
                    free(codes); free(tgt); free(rows); free(enc);
                    free(target); goto oom;
                }
                memcpy(sorted, codes, (size_t)mp * sizeof(int));
                qsort(sorted, (size_t)mp, sizeof(int), cmp_int);
                /* distinct with count/sum via second pass */
                typedef struct { int code, count; double sum; } CS;
                CS *cs = malloc((size_t)mp * sizeof(CS));
                if (!cs) {
                    free(sorted); free(codes); free(tgt); free(rows);
                    free(enc); free(target); goto oom;
                }
                int u = 0;
                for (int t = 0; t < mp; t++) {
                    if (t == 0 || sorted[t] != sorted[t - 1]) {
                        cs[u].code = sorted[t]; cs[u].count = 0; cs[u].sum = 0;
                        u++;
                    }
                }
                for (int t = 0; t < mp; t++) {
                    int lo = 0, hi = u - 1, pos = 0;
                    while (lo <= hi) {
                        int mid = (lo + hi) / 2;
                        if (cs[mid].code == codes[t]) { pos = mid; break; }
                        if (cs[mid].code < codes[t]) lo = mid + 1;
                        else hi = mid - 1;
                    }
                    cs[pos].count++;
                    cs[pos].sum += tgt[t];
                }
                /* keep most frequent MAX_CAT_CODES (simple selection
                 * sort by count desc when needed) */
                if (u > MAX_CAT_CODES) {
                    for (int a = 0; a < MAX_CAT_CODES; a++) {
                        int best = a;
                        for (int bb = a + 1; bb < u; bb++)
                            if (cs[bb].count > cs[best].count) best = bb;
                        CS tmp = cs[a]; cs[a] = cs[best]; cs[best] = tmp;
                    }
                    u = MAX_CAT_CODES;
                }
                m->cat_n_codes[j] = u;
                for (int t = 0; t < u; t++) {
                    m->cat_codes[(size_t)j * MAX_CAT_CODES + t] = cs[t].code;
                    m->cat_enc[(size_t)j * MAX_CAT_CODES + t] =
                        (cs[t].sum + cfg.cat_prior_weight * prior) /
                        (cs[t].count + cfg.cat_prior_weight);
                }
                free(sorted); free(cs);
            }
            free(codes); free(tgt); free(rows); free(enc);
        }
        free(target);
        m->cat_encoding = 1;
        Xtrain = Xw;
        if (has_val) {
            Xvw = malloc((size_t)n_val * d * sizeof(double));
            if (!Xvw) goto oom;
            for (int i = 0; i < n_val; i++)
                encode_row(m, &X_val[(size_t)i * d], &Xvw[(size_t)i * d]);
            Xval = Xvw;
        }
    }

    if (cfg.efb) {
        int *exclude = malloc((size_t)d * sizeof(int));
        if (!exclude) goto oom;
        for (int j = 0; j < d; j++)
            exclude[j] = m->categorical[j] ||
                         (cfg.monotone_constraints &&
                          cfg.monotone_constraints[j] != 0);
        m->efb = ml_efb_fit_excl(Xtrain, n, d,
                                 cfg.efb_max_conflict_rate, exclude);
        free(exclude);
        if (!m->efb) goto oom;
        int nb = m->efb->n_bundles;
        Xb = malloc((size_t)n * nb * sizeof(double));
        cat_b = calloc((size_t)nb, sizeof(int));
        mono_b = calloc((size_t)nb, sizeof(int));
        if (!Xb || !cat_b || !mono_b) goto oom;
        ml_efb_transform(m->efb, Xtrain, n, Xb);
        for (int j = 0; j < d; j++) {
            if (!m->efb->passthrough[j]) continue;
            int b = m->efb->bundle_of[j];
            cat_b[b] = cat_bin ? cat_bin[j] : m->categorical[j];
            mono_b[b] = cfg.monotone_constraints
                            ? cfg.monotone_constraints[j] : 0;
        }
        if (has_val) {
            Xvb = malloc((size_t)n_val * nb * sizeof(double));
            if (!Xvb) goto oom;
            ml_efb_transform(m->efb, Xval, n_val, Xvb);
            Xval = Xvb;
        }
        Xtrain = Xb;
        cfg.categorical = cat_b;
        cfg.monotone_constraints = mono_b;
        d = nb;
        m->d = nb;
    }

    {
        Cfg cfg_bin = cfg;
        if (cat_bin && !cfg.efb) cfg_bin.categorical = cat_bin;
        if (binning_build(&binning, Xtrain, n, d, &cfg_bin) != 0) goto oom;
    }
    m->n_bins = binning.n_bins; /* shared during fit; ownership
                                   transferred at cleanup below */

    bins = malloc((size_t)n * d * sizeof(unsigned short));
    F = calloc((size_t)n * K, sizeof(double));
    Fv = has_val ? calloc((size_t)n_val * K, sizeof(double)) : NULL;
    g = malloc((size_t)n * sizeof(double));
    h = malloc((size_t)n * sizeof(double));
    order = malloc((size_t)n * sizeof(int));
    idx = malloc((size_t)n * sizeof(int));
    feat_tree = malloc((size_t)d * sizeof(int));
    scratch = malloc((size_t)d * sizeof(int));
    if (cfg.colsample_bylevel < 1.0)
        feat_level = malloc((size_t)cfg.max_depth * d * sizeof(int));
    if (cfg.goss) goss_w = malloc((size_t)n * sizeof(double));
    if (!bins || !F || (has_val && !Fv) || !g || !h || !order || !idx ||
        !feat_tree || !scratch || (cfg.goss && !goss_w) ||
        (cfg.colsample_bylevel < 1.0 && !feat_level))
        goto oom;

    if (is_clf) {
        m->init_logits = calloc((size_t)K, sizeof(double));
        if (!m->init_logits) goto oom;
        int *cnt = calloc((size_t)K, sizeof(int));
        if (!cnt) goto oom;
        for (int i = 0; i < n; i++)
            if (y_cls[i] >= 0 && y_cls[i] < K) cnt[y_cls[i]]++;
        for (int k = 0; k < K; k++)
            m->init_logits[k] = log((cnt[k] + 0.5) / (n + 0.5 * K));
        free(cnt);
    } else {
        double s = 0;
        for (int i = 0; i < n; i++) s += y_reg[i];
        m->init = s / n;
    }
    for (int i = 0; i < n; i++)
        for (int k = 0; k < K; k++)
            F[(size_t)i * K + k] = is_clf ? m->init_logits[k] : m->init;
    if (has_val)
        for (int i = 0; i < n_val; i++)
            for (int k = 0; k < K; k++)
                Fv[(size_t)i * K + k] = is_clf ? m->init_logits[k] : m->init;
    {
        int par = cfg.n_threads > 1 && (long long)n * d > 200000;
#pragma omp parallel for schedule(dynamic,64) num_threads(cfg.n_threads) if(par)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++)
                bins[(size_t)i * d + j] = (unsigned short)bin_of(
                    &binning, j, Xtrain[(size_t)i * d + j]);
    }

    m->cap_trees = cfg.n_estimators * K;
    m->trees = calloc((size_t)m->cap_trees, sizeof(Tree));
    m->tree_weights = malloc((size_t)m->cap_trees * sizeof(double));
    if (!m->trees || !m->tree_weights) goto oom;
    for (int t = 0; t < m->cap_trees; t++) m->tree_weights[t] = 1.0;

    int sub_n = (int)(cfg.subsample * n);
    if (sub_n < 1) sub_n = 1;
    if (sub_n > n) sub_n = n;

    double best_score = 1e300;
    int best_round = 0, rounds_done = 0, since_best = 0;
    for (int round = 0; round < cfg.n_estimators; round++) {
        for (int i = 0; i < n; i++) order[i] = i;
        if (sub_n < n) shuffle_int(order, n, rng);

        /* DART: choose dropped trees per class, compute their
         * contribution so gradients see the model without them. */
        int *dropped = NULL;      /* tree indices dropped this round */
        int n_dropped = 0;
        double *drop_contrib = NULL;   /* n x K, lr*sum w_t T_t */
        double *drop_contrib_v = NULL; /* n_val x K */
        int *drop_count_k = NULL;      /* K */
        if (cfg.dart && round > 0) {
            dropped = malloc((size_t)m->n_trees * sizeof(int));
            drop_count_k = calloc((size_t)K, sizeof(int));
            drop_contrib = calloc((size_t)n * K, sizeof(double));
            if (has_val)
                drop_contrib_v = calloc((size_t)n_val * K, sizeof(double));
            if (!dropped || !drop_count_k || !drop_contrib ||
                (has_val && !drop_contrib_v)) {
                free(dropped); free(drop_count_k);
                free(drop_contrib); free(drop_contrib_v);
                goto oom;
            }
            for (int t = 0; t < m->n_trees; t++)
                if (ml_rng_uniform(rng) < cfg.dart_rate) {
                    dropped[n_dropped++] = t;
                    drop_count_k[t % K]++;
                }
            for (int di = 0; di < n_dropped; di++) {
                int t = dropped[di], k = t % K;
                double w = cfg.learning_rate * m->tree_weights[t];
                int par = cfg.n_threads > 1 && n > 4096;
#pragma omp parallel for schedule(dynamic,64) num_threads(cfg.n_threads) if(par)
                for (int i = 0; i < n; i++)
                    drop_contrib[(size_t)i * K + k] +=
                        w * tree_predict_row(&m->trees[t],
                                             &Xtrain[(size_t)i * d]);
                if (has_val)
                    for (int i = 0; i < n_val; i++)
                        drop_contrib_v[(size_t)i * K + k] +=
                            w * tree_predict_row(&m->trees[t],
                                                 &Xval[(size_t)i * d]);
            }
        }
        /* effective scores for gradient computation */
        const double *Feff = F;
        double *Fwo = NULL;
        if (n_dropped > 0) {
            Fwo = malloc((size_t)n * K * sizeof(double));
            if (!Fwo) {
                free(dropped); free(drop_count_k);
                free(drop_contrib); free(drop_contrib_v);
                goto oom;
            }
            for (size_t i = 0; i < (size_t)n * K; i++)
                Fwo[i] = F[i] - drop_contrib[i];
            Feff = Fwo;
        }

        double *gall = NULL, *hall = NULL;
        if (is_clf) {
            gall = malloc((size_t)K * n * sizeof(double));
            hall = malloc((size_t)K * n * sizeof(double));
            if (!gall || !hall) {
                free(gall); free(hall); free(Fwo);
                free(dropped); free(drop_count_k);
                free(drop_contrib); free(drop_contrib_v);
                goto oom;
            }
            int par = cfg.n_threads > 1 && n > 4096;
#pragma omp parallel for schedule(dynamic,256) num_threads(cfg.n_threads) if(par)
            for (int i = 0; i < n; i++) {
                double mx = Feff[(size_t)i * K];
                for (int k = 1; k < K; k++)
                    if (Feff[(size_t)i * K + k] > mx) mx = Feff[(size_t)i * K + k];
                double s = 0;
                for (int k = 0; k < K; k++) s += exp(Feff[(size_t)i * K + k] - mx);
                for (int k = 0; k < K; k++) {
                    double p = exp(Feff[(size_t)i * K + k] - mx) / s;
                    gall[(size_t)k * n + i] = p - (y_cls[i] == k ? 1.0 : 0.0);
                    double hh = p * (1.0 - p);
                    hall[(size_t)k * n + i] = hh < 1e-6 ? 1e-6 : hh;
                }
            }
        }
        int round_oom = 0;
        for (int k = 0; k < K && !round_oom; k++) {
            if (is_clf) {
                memcpy(g, &gall[(size_t)k * n], (size_t)n * sizeof(double));
                memcpy(h, &hall[(size_t)k * n], (size_t)n * sizeof(double));
            } else {
                int par = cfg.n_threads > 1 && n > 4096;
#pragma omp parallel for schedule(dynamic,256) num_threads(cfg.n_threads) if(par)
                for (int i = 0; i < n; i++) { g[i] = Feff[i] - y_reg[i]; h[i] = 1.0; }
            }
            draw_feature_mask(feat_tree, d, cfg.colsample_bytree, rng, scratch);
            if (feat_level) {
                for (int depth = 0; depth < cfg.max_depth; depth++) {
                    int *mask = &feat_level[(size_t)depth * d];
                    draw_feature_mask(mask, d, cfg.colsample_bylevel, rng,
                                      scratch);
                    int any = 0;
                    for (int j = 0; j < d; j++) {
                        mask[j] = mask[j] && feat_tree[j];
                        any += mask[j];
                    }
                    if (!any) { /* keep one bytree feature */
                        for (int j = 0; j < d; j++)
                            if (feat_tree[j]) { mask[j] = 1; break; }
                    }
                }
            }
            int fit_n = sub_n;
            if (cfg.goss) {
                fit_n = ml_goss_sample(g, n, cfg.goss_top_rate,
                                       cfg.goss_other_rate, rng,
                                       idx, goss_w);
                if (fit_n <= 0) { round_oom = 1; break; }
                for (int t = 0; t < fit_n; t++) {
                    int i = idx[t];
                    g[i] *= goss_w[t];
                    h[i] *= goss_w[t];
                }
            } else {
                memcpy(idx, order, (size_t)sub_n * sizeof(int));
            }
            Tree *tree = &m->trees[m->n_trees];
            if (fit_tree(tree, bins, g, h, idx, fit_n, &binning, &cfg, d,
                         feat_tree, feat_level) != 0) {
                round_oom = 1;
                break;
            }
            int t_new = m->n_trees++;
            int kd = drop_count_k ? drop_count_k[k] : 0;
            double w_new = kd > 0 ? 1.0 / (kd + 1) : 1.0;
            m->tree_weights[t_new] = w_new;
            /* F update: F = Fwo_k + dropped_contrib_k * kd/(kd+1)
             *             + lr * w_new * T_new   (per class k) */
            {
                int par = cfg.n_threads > 1 && n > 4096;
                double keep = kd > 0 ? (double)kd / (kd + 1) : 1.0;
#pragma omp parallel for schedule(dynamic,256) num_threads(cfg.n_threads) if(par)
                for (int i = 0; i < n; i++) {
                    double base = kd > 0
                        ? Feff[(size_t)i * K + k] +
                              keep * drop_contrib[(size_t)i * K + k]
                        : F[(size_t)i * K + k];
                    F[(size_t)i * K + k] = base + cfg.learning_rate * w_new *
                        tree_predict_row(tree, &Xtrain[(size_t)i * d]);
                }
                if (has_val) {
                    for (int i = 0; i < n_val; i++) {
                        double base = Fv[(size_t)i * K + k];
                        if (kd > 0)
                            base = base - drop_contrib_v[(size_t)i * K + k] +
                                   keep * drop_contrib_v[(size_t)i * K + k];
                        Fv[(size_t)i * K + k] = base +
                            cfg.learning_rate * w_new *
                                tree_predict_row(tree, &Xval[(size_t)i * d]);
                    }
                }
            }
        }
        /* rescale dropped tree weights (after F update used old ones) */
        if (n_dropped > 0) {
            for (int di = 0; di < n_dropped; di++) {
                int t = dropped[di];
                int kd = drop_count_k[t % K];
                m->tree_weights[t] *= (double)kd / (kd + 1);
            }
        }
        free(gall); free(hall); free(Fwo);
        free(dropped); free(drop_count_k);
        free(drop_contrib); free(drop_contrib_v);
        if (round_oom) goto oom;
        rounds_done = round + 1;

        if (early) {
            double score;
            if (is_clf) {
                double ll = 0;
                for (int i = 0; i < n_val; i++) {
                    double mx = Fv[(size_t)i * K];
                    for (int k = 1; k < K; k++)
                        if (Fv[(size_t)i * K + k] > mx) mx = Fv[(size_t)i * K + k];
                    double s = 0;
                    for (int k = 0; k < K; k++)
                        s += exp(Fv[(size_t)i * K + k] - mx);
                    int yv = y_val_cls[i];
                    double p = (yv >= 0 && yv < K)
                                   ? exp(Fv[(size_t)i * K + yv] - mx) / s
                                   : 1e-15;
                    if (p < 1e-15) p = 1e-15;
                    ll -= log(p);
                }
                score = ll / n_val;
            } else {
                double se = 0;
                for (int i = 0; i < n_val; i++) {
                    double e = Fv[i] - y_val_reg[i];
                    se += e * e;
                }
                score = se / n_val;
            }
            if (score < best_score - 1e-12) {
                best_score = score; best_round = rounds_done; since_best = 0;
            } else if (++since_best >= cfg.early_stopping_rounds) {
                break;
            }
        }
    }

    if (early && best_round > 0) {
        model_free_trees(m, best_round * K);
        m->best_iteration = best_round;
    } else {
        m->best_iteration = rounds_done;
    }

    free(bins); free(F); free(Fv); free(g); free(h); free(order); free(idx);
    free(feat_tree); free(feat_level); free(scratch);
    free(Xw); free(Xvw); free(cat_bin);
    free(Xb); free(Xvb); free(cat_b); free(mono_b); free(goss_w);
    if (m->n_bins == binning.n_bins) binning.n_bins = NULL;
    binning_free(&binning);
    return m;

oom:
    free(bins); free(F); free(Fv); free(g); free(h); free(order); free(idx);
    free(feat_tree); free(feat_level); free(scratch);
    free(Xw); free(Xvw); free(cat_bin);
    free(Xb); free(Xvb); free(cat_b); free(mono_b); free(goss_w);
    if (m->n_bins && m->n_bins == binning.n_bins) binning.n_bins = NULL;
    binning_free(&binning);
    ml_hist_gbm_free(m);
    return NULL;
}

MlHistGbm *ml_hist_gbm_regressor_fit(const double *X, const double *y,
                                     int n, int d,
                                     const MlHistGbmConfig *cfg,
                                     const double *X_val, const double *y_val,
                                     int n_val, MlRng *rng) {
    return fit_core(X, y, NULL, n, d, 1, cfg, X_val, y_val, NULL, n_val, rng);
}

MlHistGbm *ml_hist_gbm_classifier_fit(const double *X, const int *y,
                                      int n, int d, int classes,
                                      const MlHistGbmConfig *cfg,
                                      const double *X_val, const int *y_val,
                                      int n_val, MlRng *rng) {
    return fit_core(X, NULL, y, n, d, classes, cfg, X_val, NULL, y_val,
                    n_val, rng);
}

/* ---------------- permutation importance ---------------- */
void ml_permutation_importance(MlScoreFn score_fn, void *ctx,
                               const double *X, int n, int d,
                               int n_repeats, MlRng *rng, double *out) {
    if (!score_fn || !X || !out || n <= 0 || d <= 0) return;
    if (n_repeats <= 0) n_repeats = 1;
    MlRng local_rng;
    if (!rng) { ml_rng_seed(&local_rng, 987654321ULL); rng = &local_rng; }
    double baseline = score_fn(ctx, X, n);
    double *copy = malloc((size_t)n * d * sizeof(double));
    double *col = malloc((size_t)n * sizeof(double));
    if (!copy || !col) { free(copy); free(col); return; }
    memcpy(copy, X, (size_t)n * d * sizeof(double));
    for (int j = 0; j < d; j++) {
        for (int i = 0; i < n; i++) col[i] = X[(size_t)i * d + j];
        double sum = 0;
        for (int r = 0; r < n_repeats; r++) {
            double *sh = malloc((size_t)n * sizeof(double));
            if (!sh) break;
            memcpy(sh, col, (size_t)n * sizeof(double));
            for (int i = n - 1; i > 0; i--) {
                int k = ml_rng_int(rng, i + 1);
                double tmp = sh[i]; sh[i] = sh[k]; sh[k] = tmp;
            }
            for (int i = 0; i < n; i++) copy[(size_t)i * d + j] = sh[i];
            free(sh);
            sum += score_fn(ctx, copy, n);
        }
        out[j] = baseline - sum / n_repeats;
        for (int i = 0; i < n; i++) copy[(size_t)i * d + j] = col[i];
    }
    free(copy); free(col);
}
