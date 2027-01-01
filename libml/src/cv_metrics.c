#include "libml.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void shuffle_idx(int *idx, int n, MlRng *rng){
    for (int i = n-1; i > 0; i--){
        int j = ml_rng_int(rng, i+1);
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}
void ml_kfold(int n, int k, int shuffle, MlRng *rng, int *fold_id){
    int *idx = malloc(n*sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    if (shuffle) shuffle_idx(idx, n, rng);
    for (int pos = 0; pos < n; pos++) fold_id[idx[pos]] = pos % k;
    free(idx);
}
void ml_stratified_kfold(const int *y, int n, int k, MlRng *rng, int *fold_id){
    int classes = 0;
    for (int i = 0; i < n; i++) if (y[i]+1 > classes) classes = y[i]+1;
    int *idx = malloc(n*sizeof(int));
    for (int c = 0; c < classes; c++){
        int m = 0;
        for (int i = 0; i < n; i++) if (y[i] == c) idx[m++] = i;
        shuffle_idx(idx, m, rng);
        for (int pos = 0; pos < m; pos++) fold_id[idx[pos]] = pos % k;
    }
    free(idx);
}
double ml_cross_val_score(int n, const int *fold_id, int k,
                          MlCvScoreFn score_fn, void *ctx, double *scores_out){
    return ml_cross_val_score_mt(n, fold_id, k, score_fn, ctx, scores_out, 1);
}
/* Parallel over folds. Each fold allocates its own train/test
 * buffers and writes only scores_out[f]; the mean is summed
 * sequentially in fold order afterwards, so scores and mean are
 * bitwise identical to the sequential version (provided score_fn
 * itself is deterministic and thread-safe -- see header). */
double ml_cross_val_score_mt(int n, const int *fold_id, int k,
                             MlCvScoreFn score_fn, void *ctx,
                             double *scores_out, int n_threads){
    double *scores = scores_out ? scores_out
                                : malloc((size_t)k*sizeof(double));
    int nt = 1;
#ifdef _OPENMP
    int mx = omp_get_max_threads();
    nt = n_threads <= 0 ? mx : (n_threads < mx ? n_threads : mx);
    if (nt > k) nt = k;
    if (nt < 1) nt = 1;
#else
    (void)n_threads; (void)nt;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
    for (int f = 0; f < k; f++){
        int *train = malloc(n*sizeof(int)), *test = malloc(n*sizeof(int));
        int ntr = 0, nte = 0;
        for (int i = 0; i < n; i++)
            if (fold_id[i] == f) test[nte++] = i; else train[ntr++] = i;
        scores[f] = score_fn(train, ntr, test, nte, ctx);
        free(train); free(test);
    }
    double sum = 0;
    for (int f = 0; f < k; f++) sum += scores[f];
    if (!scores_out) free(scores);
    return sum/k;
}

/* ---------- metrics ---------- */
static void counts(const int *yt, const int *yp, int n, int pos,
                   int *tp, int *fp, int *fn){
    *tp = *fp = *fn = 0;
    for (int i = 0; i < n; i++){
        if (yp[i] == pos && yt[i] == pos) (*tp)++;
        else if (yp[i] == pos) (*fp)++;
        else if (yt[i] == pos) (*fn)++;
    }
}
double ml_precision(const int *yt, const int *yp, int n, int pos){
    int tp, fp, fn; counts(yt, yp, n, pos, &tp, &fp, &fn);
    return tp+fp ? (double)tp/(tp+fp) : 0.0;
}
double ml_recall(const int *yt, const int *yp, int n, int pos){
    int tp, fp, fn; counts(yt, yp, n, pos, &tp, &fp, &fn);
    return tp+fn ? (double)tp/(tp+fn) : 0.0;
}
double ml_f1(const int *yt, const int *yp, int n, int pos){
    double p = ml_precision(yt, yp, n, pos), r = ml_recall(yt, yp, n, pos);
    return p+r ? 2*p*r/(p+r) : 0.0;
}
typedef struct { double score; int y; } ScoreY;
static int cmp_score(const void *a, const void *b){
    double d = ((const ScoreY*)a)->score - ((const ScoreY*)b)->score;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}
double ml_roc_auc(const int *y_true, const double *y_score, int n){
    ScoreY *s = malloc(n*sizeof(ScoreY));
    long npos = 0;
    for (int i = 0; i < n; i++){ s[i].score = y_score[i]; s[i].y = y_true[i]; npos += y_true[i]==1; }
    long nneg = n - npos;
    if (npos == 0 || nneg == 0){ free(s); return 0.5; }
    qsort(s, n, sizeof(ScoreY), cmp_score);
    /* average ranks for ties (1-based) */
    double rank_sum_pos = 0;
    int i = 0;
    while (i < n){
        int j = i;
        while (j+1 < n && s[j+1].score == s[i].score) j++;
        double avg_rank = (i+1 + j+1)/2.0;
        for (int m = i; m <= j; m++) if (s[m].y == 1) rank_sum_pos += avg_rank;
        i = j+1;
    }
    free(s);
    return (rank_sum_pos - npos*(npos+1)/2.0) / ((double)npos*nneg);
}
double ml_log_loss(const int *y_true, const double *y_proba, int n){
    double eps = 1e-15, s = 0;
    for (int i = 0; i < n; i++){
        double p = y_proba[i] < eps ? eps : y_proba[i] > 1-eps ? 1-eps : y_proba[i];
        s += y_true[i] ? log(p) : log(1-p);
    }
    return -s/n;
}
