/* model_internal.h - shared internals for trees2.c / efb.c / onnx.c /
 * mlp.c. NOT a public header: layout may change without notice. */
#ifndef LIBML_MODEL_INTERNAL_H
#define LIBML_MODEL_INTERNAL_H
#include "libml.h"

#define ML_MAX_CAT_CODES 128

/* ---- histogram GBM tree storage (trees2.c) ---- */
typedef struct {
    int is_leaf;
    double value;          /* leaf output (before learning rate/weight) */
    int feature;
    int left, right;       /* node indices */
    int missing_only;      /* split: NaN -> left, everything else -> right */
    int missing_go_left;   /* learned NaN direction (non-missing_only) */
    int is_categorical;
    int cat_code;          /* categorical: code==cat_code -> left */
    double threshold;      /* numeric: x <= threshold -> left */
    double gain;
} MlGbmNode;

typedef struct { MlGbmNode *nodes; int n_nodes, cap; } MlGbmTree;

/* ---- exclusive feature bundling (efb.c) ---- */
struct MlEfb {
    int d;                 /* original feature count */
    int n_bundles;         /* bundled feature count (<= d) */
    int *bundle_of;        /* d: bundle index per original feature */
    int *bundle_size;      /* n_bundles */
    int *passthrough;      /* d: 1 = copied unchanged (singleton/dense) */
    double *offset;        /* d: encoding offset within its bundle */
    double *vmin, *vmax;   /* d: nonzero value range seen at fit */
};

/* exclude: d entries 0/1 or NULL; excluded features are passthrough. */
MlEfb *ml_efb_fit_excl(const double *X, int n, int d,
                       double max_conflict_rate, const int *exclude);

/* ---- histogram GBM model (trees2.c) ---- */
struct MlHistGbm {
    int is_classifier;
    int d, classes;        /* d = bundled dim trees see; classes==1 reg */
    int d_orig;            /* input dim before EFB (== d when efb off) */
    MlEfb *efb;            /* owned, or NULL */
    double lr;
    double init;           /* regressor initial prediction */
    double *init_logits;   /* classifier: classes entries */
    MlGbmTree *trees;      /* rounds * trees_per_round */
    double *tree_weights;  /* per-tree weight (DART rescaling; else 1) */
    int n_trees, cap_trees;
    int trees_per_round;   /* 1 regressor, classes classifier */
    int best_iteration;    /* rounds used by predict */
    int *categorical;      /* d_orig, original flags */
    int *n_bins;           /* d (bundled) */
    /* ordered target encoding predict map (cat_encoding=1) */
    int cat_encoding;
    int *cat_codes;        /* d_orig x ML_MAX_CAT_CODES */
    int *cat_n_codes;      /* d_orig */
    double *cat_enc;       /* d_orig x ML_MAX_CAT_CODES */
    double *cat_prior;     /* d_orig */
};

/* ---- MLP helper (mlp.c) ---- */
struct MlMlp {
    MlLinear *layers; int n_layers;
    int d, out_dim, is_classifier;
    double final_loss;
};

#endif
