/* trees2.c - histogram GBM + permutation importance. See libml.h. */
#include "libml.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BINS_CAP 256
#define MAX_CAT_CODES 128
#define LAMBDA 1.0
#define MIN_GAIN 1e-12
#define MISSING_BIN 0xFFFF

/* ---------------- tree storage ---------------- */
typedef struct {
    int is_leaf;
    double value;          /* leaf output (before learning rate) */
    int feature;
    int left, right;       /* node indices */
    int missing_only;      /* split: NaN -> left, everything else -> right */
    int missing_go_left;   /* learned NaN direction (non-missing_only) */
    int is_categorical;
    int cat_code;          /* categorical: code==cat_code -> left */
    double threshold;      /* numeric: x <= threshold -> left */
    double gain;
} Node;

typedef struct { Node *nodes; int n_nodes, cap; } Tree;

struct MlHistGbm {
    int is_classifier;
    int d, classes;        /* classes==1 for regressor */
    double lr;
    double init;           /* regressor initial prediction */
    double *init_logits;   /* classifier: classes entries */
    Tree *trees;           /* rounds * trees_per_round */
    int n_trees, cap_trees;
    int trees_per_round;   /* 1 regressor, classes classifier */
    int best_iteration;    /* rounds used by predict */
    /* binning metadata (kept for importance/debug; predict uses nodes) */
    int *categorical;      /* d */
    int *n_bins;           /* d */
};

MlHistGbmConfig ml_hist_gbm_default_config(void) {
    MlHistGbmConfig c;
    c.n_estimators = 200;
    c.learning_rate = 0.1;
    c.max_depth = 6;
    c.min_samples_leaf = 1;
    c.subsample = 1.0;
    c.max_bins = 255;
    c.early_stopping_rounds = 0;
    c.categorical = NULL;
    return c;
}

typedef struct {
    int n_estimators, max_depth, min_samples_leaf, max_bins;
    int early_stopping_rounds;
    double learning_rate, subsample;
    const int *categorical;
} Cfg;

static Cfg sanitize(const MlHistGbmConfig *in) {
    MlHistGbmConfig d = ml_hist_gbm_default_config();
    if (in) d = *in;
    Cfg c;
    c.n_estimators = d.n_estimators > 0 ? d.n_estimators : 100;
    c.learning_rate = d.learning_rate > 0 ? d.learning_rate : 0.1;
    c.max_depth = d.max_depth == 0 ? 6 : (d.max_depth < 0 ? 32 : d.max_depth);
    if (c.max_depth > 32) c.max_depth = 32;
    c.min_samples_leaf = d.min_samples_leaf > 0 ? d.min_samples_leaf : 1;
    c.subsample = (d.subsample > 0 && d.subsample <= 1.0) ? d.subsample : 1.0;
    c.max_bins = d.max_bins <= 0 ? 255 : d.max_bins;
    if (c.max_bins < 2) c.max_bins = 2;
    if (c.max_bins > MAX_BINS_CAP) c.max_bins = MAX_BINS_CAP;
    c.early_stopping_rounds = d.early_stopping_rounds > 0
                                  ? d.early_stopping_rounds : 0;
    c.categorical = d.categorical;
    return c;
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
static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void binning_free(Binning *b) {
    free(b->categorical); free(b->n_bins); free(b->n_thresh);
    free(b->thresh); free(b->n_codes); free(b->codes);
    memset(b, 0, sizeof *b);
}

/* Build binning from training X. Returns 0 ok, -1 alloc failure. */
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
            /* distinct codes with counts, keep most frequent 128 */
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
            b->n_bins[j] = keep + 1; /* + "other" bin */
        } else {
            qsort(col, (size_t)m, sizeof(double), cmp_double);
            /* count distinct */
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
                /* a threshold at the max would leave the top bin empty */
                while (nt > 0 && th[nt - 1] >= col[m - 1]) nt--;
            }
            b->n_thresh[j] = nt;
            b->n_bins[j] = nt + 1;
        }
    }
    free(col);
    return 0;
}

/* Bin index for one value, or MISSING_BIN. */
static int bin_of(const Binning *b, int j, double v) {
    if (isnan(v)) return MISSING_BIN;
    if (b->categorical[j]) {
        int code = (int)lround(v);
        const int *codes = &b->codes[(size_t)j * MAX_CAT_CODES];
        for (int i = 0; i < b->n_codes[j]; i++)
            if (codes[i] == code) return i;
        return b->n_codes[j]; /* other */
    }
    const double *th = &b->thresh[(size_t)j * (MAX_BINS_CAP - 1)];
    int lo = 0, hi = b->n_thresh[j]; /* bin = #{t < v} */
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (th[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* ---------------- tree building ---------------- */
typedef struct {
    const unsigned short *bins; /* n x d */
    const double *g, *h;        /* n */
    const Binning *binning;
    const Cfg *cfg;
    int d;
    Tree *tree;
    int oom;
} BuildCtx;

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

typedef struct {
    int feature, missing_only, missing_go_left, is_categorical;
    int bin_thr;    /* numeric: bin<=bin_thr -> left; cat: bin==bin_thr */
    double gain;
} Split;

/* Gain of a partition given left/right gradient sums. */
static double split_gain(double GL, double HL, double GR, double HR,
                         double G, double H) {
    return 0.5 * (GL * GL / (HL + LAMBDA) + GR * GR / (HR + LAMBDA) -
                  G * G / (H + LAMBDA));
}

/* Try one candidate (non-missing left sums + missing aggregates),
 * both missing directions. Updates *best if better. */
static void consider(BuildCtx *ctx, Split *best, int feature,
                     int missing_only, int is_cat, int bin_thr,
                     double GL0, double HL0, int cL0,
                     double Gtot, double Htot, int ctot,
                     double Gm, double Hm, int cm) {
    int min_leaf = ctx->cfg->min_samples_leaf;
    for (int dir = 0; dir < 2; dir++) {
        if (cm == 0 && dir == 1) break;
        if (missing_only && dir == 1) break; /* one orientation suffices */
        double GL, HL; int cL;
        if (missing_only) { GL = Gm; HL = Hm; cL = cm; }
        else if (dir == 0) { GL = GL0 + Gm; HL = HL0 + Hm; cL = cL0 + cm; }
        else { GL = GL0; HL = HL0; cL = cL0; }
        int cR = ctot - cL;
        if (cL < min_leaf || cR < min_leaf) continue;
        double gain = split_gain(GL, HL, Gtot - GL, Htot - HL, Gtot, Htot);
        if (gain > best->gain) {
            best->feature = feature;
            best->missing_only = missing_only;
            best->missing_go_left = missing_only ? 1 : (dir == 0);
            best->is_categorical = is_cat;
            best->bin_thr = bin_thr;
            best->gain = gain;
        }
    }
}

/* Recursive build over idx[0..cnt). Returns node index or -1 on OOM. */
static int build_node(BuildCtx *ctx, int *idx, int cnt, int depth) {
    int node_idx = tree_new_node(ctx->tree);
    if (node_idx < 0) { ctx->oom = 1; return -1; }
    double G = 0, H = 0;
    for (int i = 0; i < cnt; i++) { G += ctx->g[idx[i]]; H += ctx->h[idx[i]]; }

    Split best; memset(&best, 0, sizeof best);
    best.feature = -1; best.gain = MIN_GAIN;

    if (depth < ctx->cfg->max_depth &&
        cnt >= 2 * ctx->cfg->min_samples_leaf) {
        int d = ctx->d;
        /* histograms: d x MAX_BINS_CAP */
        double *hg = calloc((size_t)d * MAX_BINS_CAP, sizeof(double));
        double *hh = calloc((size_t)d * MAX_BINS_CAP, sizeof(double));
        int *hc = calloc((size_t)d * MAX_BINS_CAP, sizeof(int));
        double *mg = calloc((size_t)d, sizeof(double));
        double *mh = calloc((size_t)d, sizeof(double));
        int *mc = calloc((size_t)d, sizeof(int));
        if (!hg || !hh || !hc || !mg || !mh || !mc) {
            free(hg); free(hh); free(hc); free(mg); free(mh); free(mc);
            ctx->oom = 1; return -1;
        }
        for (int i = 0; i < cnt; i++) {
            int row = idx[i];
            double gi = ctx->g[row], hi = ctx->h[row];
            const unsigned short *brow = &ctx->bins[(size_t)row * d];
            for (int j = 0; j < d; j++) {
                int bin = brow[j];
                if (bin == MISSING_BIN) { mg[j] += gi; mh[j] += hi; mc[j]++; }
                else {
                    size_t o = (size_t)j * MAX_BINS_CAP + bin;
                    hg[o] += gi; hh[o] += hi; hc[o]++;
                }
            }
        }
        for (int j = 0; j < d; j++) {
            const Binning *b = ctx->binning;
            int nb = b->n_bins[j];
            double Gm = mg[j], Hm = mh[j]; int cm = mc[j];
            if (cm > 0 && cm < cnt)
                consider(ctx, &best, j, 1, b->categorical[j], -1,
                         0, 0, 0, G, H, cnt, Gm, Hm, cm);
            if (b->categorical[j]) {
                /* one-vs-rest for each retained code (not "other") */
                for (int bin = 0; bin < b->n_codes[j]; bin++) {
                    size_t o = (size_t)j * MAX_BINS_CAP + bin;
                    if (hc[o] == 0) continue;
                    consider(ctx, &best, j, 0, 1, bin,
                             hg[o], hh[o], hc[o], G, H, cnt, Gm, Hm, cm);
                }
            } else {
                double GL = 0, HL = 0; int cL = 0;
                for (int bin = 0; bin + 1 < nb; bin++) {
                    size_t o = (size_t)j * MAX_BINS_CAP + bin;
                    GL += hg[o]; HL += hh[o]; cL += hc[o];
                    if (cL == 0) continue;
                    consider(ctx, &best, j, 0, 0, bin,
                             GL, HL, cL, G, H, cnt, Gm, Hm, cm);
                }
            }
        }
        free(hg); free(hh); free(hc); free(mg); free(mh); free(mc);
    }

    if (best.feature < 0) {
        Node *nd = &ctx->tree->nodes[node_idx];
        nd->is_leaf = 1;
        nd->value = -G / (H + LAMBDA);
        return node_idx;
    }

    /* partition idx in place: left first */
    int j = best.feature, nl = 0;
    for (int i = 0; i < cnt; i++) {
        int row = idx[i];
        int bin = ctx->bins[(size_t)row * ctx->d + j];
        int go_left;
        if (best.missing_only) go_left = (bin == MISSING_BIN);
        else if (bin == MISSING_BIN) go_left = best.missing_go_left;
        else if (best.is_categorical) go_left = (bin == best.bin_thr);
        else go_left = (bin <= best.bin_thr);
        if (go_left) { int tmp = idx[nl]; idx[nl] = idx[i]; idx[i] = tmp; nl++; }
    }
    int left = build_node(ctx, idx, nl, depth + 1);
    int right = build_node(ctx, idx + nl, cnt - nl, depth + 1);
    if (left < 0 || right < 0) return -1;

    Node *nd = &ctx->tree->nodes[node_idx];
    nd->is_leaf = 0;
    nd->feature = j;
    nd->left = left; nd->right = right;
    nd->missing_only = best.missing_only;
    nd->missing_go_left = best.missing_go_left;
    nd->is_categorical = best.is_categorical;
    nd->gain = best.gain;
    if (best.is_categorical && !best.missing_only)
        nd->cat_code =
            ctx->binning->codes[(size_t)j * MAX_CAT_CODES + best.bin_thr];
    if (!best.is_categorical && !best.missing_only)
        nd->threshold =
            ctx->binning->thresh[(size_t)j * (MAX_BINS_CAP - 1) + best.bin_thr];
    return node_idx;
}

/* Fit one tree on the (subsampled) rows idx[0..cnt). */
static int fit_tree(Tree *tree, const unsigned short *bins,
                    const double *g, const double *h, int *idx, int cnt,
                    const Binning *binning, const Cfg *cfg, int d) {
    memset(tree, 0, sizeof *tree);
    BuildCtx ctx;
    ctx.bins = bins; ctx.g = g; ctx.h = h; ctx.binning = binning;
    ctx.cfg = cfg; ctx.d = d; ctx.tree = tree; ctx.oom = 0;
    int root = build_node(&ctx, idx, cnt, 0);
    if (root < 0) { free(tree->nodes); memset(tree, 0, sizeof *tree); return -1; }
    return 0;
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
    free(m->trees); free(m->init_logits);
    free(m->categorical); free(m->n_bins);
    free(m);
}

int ml_hist_gbm_best_iteration(const MlHistGbm *m) {
    return m ? m->best_iteration : 0;
}
int ml_hist_gbm_n_classes(const MlHistGbm *m) {
    return m ? m->classes : 0;
}

void ml_hist_gbm_feature_importance(const MlHistGbm *m, double *out) {
    if (!m || !out) return;
    for (int j = 0; j < m->d; j++) out[j] = 0;
    double total = 0;
    for (int t = 0; t < m->n_trees; t++)
        for (int i = 0; i < m->trees[t].n_nodes; i++) {
            const Node *nd = &m->trees[t].nodes[i];
            if (!nd->is_leaf && nd->feature >= 0) {
                out[nd->feature] += nd->gain;
                total += nd->gain;
            }
        }
    if (total > 0)
        for (int j = 0; j < m->d; j++) out[j] /= total;
}

/* Raw scores: regressor F (n), classifier logits (n x classes). */
static void raw_scores(const MlHistGbm *m, const double *X, int n,
                       double *out) {
    int K = m->trees_per_round;
    for (int i = 0; i < n; i++)
        for (int k = 0; k < K; k++)
            out[(size_t)i * K + k] =
                m->is_classifier ? m->init_logits[k] : m->init;
    for (int t = 0; t < m->n_trees; t++) {
        int k = t % K;
        for (int i = 0; i < n; i++)
            out[(size_t)i * K + k] +=
                m->lr * tree_predict_row(&m->trees[t], &X[(size_t)i * m->d]);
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
static void shuffle_int(int *a, int n, MlRng *rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = ml_rng_int(rng, i + 1);
        int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
    }
}

/* Shared core. y_reg for regressor, y_cls for classifier. */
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

    Binning binning;
    if (binning_build(&binning, X, n, d, &cfg) != 0) return NULL;

    MlHistGbm *m = calloc(1, sizeof(MlHistGbm));
    unsigned short *bins = malloc((size_t)n * d * sizeof(unsigned short));
    double *F = calloc((size_t)n * K, sizeof(double));       /* train raw */
    double *Fv = has_val ? calloc((size_t)n_val * K, sizeof(double)) : NULL;
    double *g = malloc((size_t)n * sizeof(double));
    double *h = malloc((size_t)n * sizeof(double));
    int *order = malloc((size_t)n * sizeof(int));
    int *idx = malloc((size_t)n * sizeof(int));
    if (!m || !bins || !F || (has_val && !Fv) || !g || !h || !order || !idx) {
        free(bins); free(F); free(Fv); free(g); free(h); free(order); free(idx);
        binning_free(&binning); ml_hist_gbm_free(m);
        return NULL;
    }
    m->is_classifier = is_clf;
    m->d = d; m->classes = K; m->lr = cfg.learning_rate;
    m->trees_per_round = K;
    m->categorical = binning.categorical; binning.categorical = NULL;
    m->n_bins = binning.n_bins; binning.n_bins = NULL;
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
    /* binning arrays the build still needs: thresholds/codes/n_*.
     * categorical/n_bins moved to m; restore pointers for build use. */
    binning.categorical = m->categorical;
    binning.n_bins = m->n_bins;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            bins[(size_t)i * d + j] =
                (unsigned short)bin_of(&binning, j, X[(size_t)i * d + j]);

    m->cap_trees = cfg.n_estimators * K;
    m->trees = calloc((size_t)m->cap_trees, sizeof(Tree));
    if (!m->trees) goto oom;

    int sub_n = (int)(cfg.subsample * n);
    if (sub_n < 1) sub_n = 1;
    if (sub_n > n) sub_n = n;

    double best_score = 1e300;
    int best_round = 0, rounds_done = 0, since_best = 0;
    for (int round = 0; round < cfg.n_estimators; round++) {
        for (int i = 0; i < n; i++) order[i] = i;
        if (sub_n < n) shuffle_int(order, n, rng);

        /* gradients for all classes from round-start F */
        double *gall = NULL, *hall = NULL;
        if (is_clf) {
            gall = malloc((size_t)K * n * sizeof(double));
            hall = malloc((size_t)K * n * sizeof(double));
            if (!gall || !hall) { free(gall); free(hall); goto oom; }
            for (int i = 0; i < n; i++) {
                double mx = F[(size_t)i * K];
                for (int k = 1; k < K; k++)
                    if (F[(size_t)i * K + k] > mx) mx = F[(size_t)i * K + k];
                double s = 0;
                for (int k = 0; k < K; k++) s += exp(F[(size_t)i * K + k] - mx);
                for (int k = 0; k < K; k++) {
                    double p = exp(F[(size_t)i * K + k] - mx) / s;
                    gall[(size_t)k * n + i] = p - (y_cls[i] == k ? 1.0 : 0.0);
                    double hh = p * (1.0 - p);
                    hall[(size_t)k * n + i] = hh < 1e-6 ? 1e-6 : hh;
                }
            }
        }
        for (int k = 0; k < K; k++) {
            if (is_clf) {
                memcpy(g, &gall[(size_t)k * n], (size_t)n * sizeof(double));
                memcpy(h, &hall[(size_t)k * n], (size_t)n * sizeof(double));
            } else {
                for (int i = 0; i < n; i++) { g[i] = F[i] - y_reg[i]; h[i] = 1.0; }
            }
            memcpy(idx, order, (size_t)sub_n * sizeof(int));
            Tree *tree = &m->trees[m->n_trees];
            if (fit_tree(tree, bins, g, h, idx, sub_n, &binning, &cfg, d) != 0) {
                free(gall); free(hall); goto oom;
            }
            m->n_trees++;
            for (int i = 0; i < n; i++)
                F[(size_t)i * K + k] +=
                    cfg.learning_rate * tree_predict_row(tree, &X[(size_t)i * d]);
            if (has_val)
                for (int i = 0; i < n_val; i++)
                    Fv[(size_t)i * K + k] += cfg.learning_rate *
                        tree_predict_row(tree, &X_val[(size_t)i * d]);
        }
        free(gall); free(hall);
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
    binning.categorical = NULL; binning.n_bins = NULL; /* owned by m */
    binning_free(&binning);
    return m;

oom:
    free(bins); free(F); free(Fv); free(g); free(h); free(order); free(idx);
    binning.categorical = NULL; binning.n_bins = NULL;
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
            /* shuffle a fresh copy of the original column */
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
