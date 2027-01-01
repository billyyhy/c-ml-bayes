/* test_gbm3.c - GOSS, EFB, ONNX export.
 * ONNX files are validated by parsing the protobuf back with a
 * minimal generic parser and simulating TreeEnsemble / Gemm+Tanh
 * semantics, comparing against the C model's own predictions
 * (float32 tolerance). No onnxruntime in this environment, so this
 * is structural + semantic self-consistency, not a runtime check. */
#include "libml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;
static void check(const char *name, int ok, double value) {
    printf("%s %-54s %.4f\n", ok ? "PASS" : "FAIL", name, value);
    if (!ok) failures++;
}
static double unif(MlRng *r, double lo, double hi) {
    return lo + (hi - lo) * ml_rng_uniform(r);
}
static double local_r2(const double *yt, const double *yp, int n) {
    double mean = 0, sr = 0, st = 0;
    for (int i = 0; i < n; i++) mean += yt[i];
    mean /= n;
    for (int i = 0; i < n; i++) {
        sr += (yt[i] - yp[i]) * (yt[i] - yp[i]);
        st += (yt[i] - mean) * (yt[i] - mean);
    }
    return 1.0 - sr / st;
}

/* ---------- minimal protobuf parser ---------- */
typedef struct {
    int field, wire;
    unsigned long long varint;
    const unsigned char *bytes;
    size_t len;
} PbField;

static int pb_parse(const unsigned char *buf, size_t len,
                    PbField *out, int max_out) {
    size_t pos = 0;
    int cnt = 0;
    while (pos < len) {
        unsigned long long tag = 0;
        int shift = 0;
        while (pos < len) {
            unsigned char c = buf[pos++];
            tag |= (unsigned long long)(c & 0x7f) << shift;
            shift += 7;
            if (!(c & 0x80)) break;
        }
        if (cnt >= max_out) return -1;
        PbField *f = &out[cnt];
        f->field = (int)(tag >> 3);
        f->wire = (int)(tag & 7);
        f->varint = 0; f->bytes = NULL; f->len = 0;
        if (f->wire == 0) {
            unsigned long long v = 0;
            shift = 0;
            while (pos < len) {
                unsigned char c = buf[pos++];
                v |= (unsigned long long)(c & 0x7f) << shift;
                shift += 7;
                if (!(c & 0x80)) break;
            }
            f->varint = v;
        } else if (f->wire == 2) {
            unsigned long long n = 0;
            shift = 0;
            while (pos < len) {
                unsigned char c = buf[pos++];
                n |= (unsigned long long)(c & 0x7f) << shift;
                shift += 7;
                if (!(c & 0x80)) break;
            }
            if (pos + n > len) return -1;
            f->bytes = buf + pos;
            f->len = (size_t)n;
            pos += (size_t)n;
        } else if (f->wire == 5) {
            if (pos + 4 > len) return -1;
            f->bytes = buf + pos; f->len = 4; pos += 4;
        } else if (f->wire == 1) {
            if (pos + 8 > len) return -1;
            f->bytes = buf + pos; f->len = 8; pos += 8;
        } else return -1;
        cnt++;
    }
    return pos == len ? cnt : -1;
}
static const PbField *pb_find(const PbField *f, int cnt, int field) {
    for (int i = 0; i < cnt; i++)
        if (f[i].field == field) return &f[i];
    return NULL;
}
static int pb_str_eq(const PbField *f, const char *s) {
    return f && f->len == strlen(s) && memcmp(f->bytes, s, f->len) == 0;
}
/* attribute lookup inside a NodeProto field list */
static const PbField *node_attr(const PbField *node, int cnt,
                                const char *name) {
    static PbField attrs[64];
    for (int i = 0; i < cnt; i++) {
        if (node[i].field != 5) continue;
        int ac = pb_parse(node[i].bytes, node[i].len, attrs, 64);
        if (ac < 0) continue;
        const PbField *nm = pb_find(attrs, ac, 1);
        if (pb_str_eq(nm, name)) {
            /* caller must copy out before next call: return via static
             * storage of the whole attribute field list is unsafe, so
             * instead we return pointer into attrs and document that
             * the caller extracts values immediately. */
            return attrs;
        }
    }
    return NULL;
}
static int attr_ints(const PbField *node, int cnt, const char *name,
                     long long *out, int max_out) {
    const PbField *attrs = node_attr(node, cnt, name);
    if (!attrs) return -1;
    /* recount fields in attrs by scanning sentinel: we stored up to
     * the parsed count implicitly; re-derive by looking for field 8 */
    for (int i = 0; i < 64; i++) {
        if (attrs[i].field == 8 && attrs[i].wire == 2) {
            const unsigned char *p = attrs[i].bytes;
            size_t len = attrs[i].len, pos = 0;
            int c = 0;
            while (pos < len && c < max_out) {
                unsigned long long v = 0;
                int shift = 0;
                while (pos < len) {
                    unsigned char ch = p[pos++];
                    v |= (unsigned long long)(ch & 0x7f) << shift;
                    shift += 7;
                    if (!(ch & 0x80)) break;
                }
                out[c++] = (long long)v;
            }
            return c;
        }
        if (attrs[i].field == 20) break; /* type is last */
    }
    return -1;
}
static int attr_floats(const PbField *node, int cnt, const char *name,
                       float *out, int max_out) {
    const PbField *attrs = node_attr(node, cnt, name);
    if (!attrs) return -1;
    for (int i = 0; i < 64; i++) {
        if (attrs[i].field == 7 && attrs[i].wire == 2) {
            int c = (int)(attrs[i].len / 4);
            if (c > max_out) c = max_out;
            memcpy(out, attrs[i].bytes, (size_t)c * 4);
            return c;
        }
        if (attrs[i].field == 20) break;
    }
    return -1;
}
static long long attr_int(const PbField *node, int cnt, const char *name,
                          int *found) {
    const PbField *attrs = node_attr(node, cnt, name);
    *found = 0;
    if (!attrs) return 0;
    for (int i = 0; i < 64; i++) {
        if (attrs[i].field == 3 && attrs[i].wire == 0) {
            *found = 1;
            return (long long)attrs[i].varint;
        }
        if (attrs[i].field == 20) break;
    }
    return 0;
}

static unsigned char *read_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

/* Simulate one TreeEnsemble node on X (n x d), K outputs.
 * Returns max |sim - expected| where expected is n x K. */
static double simulate_tree_ensemble(const PbField *node, int ncnt,
                                     const double *X, int n, int d,
                                     int K, const double *expected,
                                     int classifier) {
    int cap = 200000;
    long long *treeids = malloc(cap * 8), *nodeids = malloc(cap * 8);
    long long *featids = malloc(cap * 8), *modes = malloc(cap * 8);
    long long *trueids = malloc(cap * 8), *falseids = malloc(cap * 8);
    long long *missing = malloc(cap * 8);
    float *values = malloc(cap * 4);
    long long *t_tree = malloc(cap * 8), *t_node = malloc(cap * 8);
    long long *t_id = malloc(cap * 8);
    float *t_w = malloc(cap * 4), *base = malloc(64 * 4);
    int nn = attr_ints(node, ncnt, "nodes_treeids", treeids, cap);
    attr_ints(node, ncnt, "nodes_nodeids", nodeids, cap);
    attr_ints(node, ncnt, "nodes_featureids", featids, cap);
    attr_floats(node, ncnt, "nodes_values", values, cap);
    attr_ints(node, ncnt, "nodes_modes", modes, cap);
    attr_ints(node, ncnt, "nodes_truenodeids", trueids, cap);
    attr_ints(node, ncnt, "nodes_falsenodeids", falseids, cap);
    attr_ints(node, ncnt, "nodes_missing_value_tracks_true", missing, cap);
    int nl;
    if (classifier) {
        nl = attr_ints(node, ncnt, "class_treeids", t_tree, cap);
        attr_ints(node, ncnt, "class_nodeids", t_node, cap);
        attr_ints(node, ncnt, "class_ids", t_id, cap);
        attr_floats(node, ncnt, "class_weights", t_w, cap);
    } else {
        nl = attr_ints(node, ncnt, "target_treeids", t_tree, cap);
        attr_ints(node, ncnt, "target_nodeids", t_node, cap);
        attr_ints(node, ncnt, "target_ids", t_id, cap);
        attr_floats(node, ncnt, "target_weights", t_w, cap);
    }
    int nb = attr_floats(node, ncnt, "base_values", base, 64);
    if (nn <= 0 || nl <= 0 || nb < K) return 1e30;
    /* index nodes by (tree,node): linear scan is fine at test size */
    int n_trees = 0;
    for (int i = 0; i < nn; i++)
        if (treeids[i] + 1 > n_trees) n_trees = (int)treeids[i] + 1;
    double maxdiff = 0;
    double *score = malloc((size_t)K * 8);
    for (int r = 0; r < n; r++) {
        for (int k = 0; k < K; k++) score[k] = base[k];
        for (int t = 0; t < n_trees; t++) {
            long long cur = 0;
            for (;;) {
                int idx = -1;
                for (int i = 0; i < nn; i++)
                    if (treeids[i] == t && nodeids[i] == cur) { idx = i; break; }
                if (idx < 0) { maxdiff = 1e30; goto done; }
                if (modes[idx] == 6) { /* LEAF */
                    for (int li = 0; li < nl; li++)
                        if (t_tree[li] == t && t_node[li] == cur)
                            score[t_id[li]] += t_w[li];
                    break;
                }
                double v = X[(size_t)r * d + featids[idx]];
                int go_true;
                if (isnan(v)) go_true = missing[idx] != 0;
                else if (modes[idx] == 0) go_true = v <= values[idx];
                else if (modes[idx] == 4) go_true = v == values[idx];
                else { maxdiff = 1e30; goto done; }
                cur = go_true ? trueids[idx] : falseids[idx];
            }
        }
        if (classifier) { /* softmax */
            double mx = score[0], s = 0;
            for (int k = 1; k < K; k++) if (score[k] > mx) mx = score[k];
            for (int k = 0; k < K; k++) { score[k] = exp(score[k] - mx); s += score[k]; }
            for (int k = 0; k < K; k++) score[k] /= s;
        }
        for (int k = 0; k < K; k++) {
            double diff = fabs(score[k] - expected[(size_t)r * K + k]);
            if (diff > maxdiff) maxdiff = diff;
        }
    }
done:
    free(score);
    free(treeids); free(nodeids); free(featids); free(modes);
    free(trueids); free(falseids); free(missing); free(values);
    free(t_tree); free(t_node); free(t_id); free(t_w); free(base);
    return maxdiff;
}

/* parse model file, return graph fields (caller frees buf) */
static int parse_graph(const char *path, unsigned char **buf_out,
                       PbField *graph, int max_graph,
                       long long *ir_out, int *has_ml_opset) {
    size_t len;
    unsigned char *buf = read_file(path, &len);
    *buf_out = buf;
    if (!buf) return -1;
    PbField model[32];
    int mc = pb_parse(buf, len, model, 32);
    if (mc < 0) return -1;
    const PbField *ir = pb_find(model, mc, 1);
    *ir_out = ir ? (long long)ir->varint : -1;
    *has_ml_opset = 0;
    for (int i = 0; i < mc; i++) {
        if (model[i].field != 8) continue;
        PbField op[8];
        int oc = pb_parse(model[i].bytes, model[i].len, op, 8);
        const PbField *dom = pb_find(op, oc, 1);
        const PbField *ver = pb_find(op, oc, 2);
        if (pb_str_eq(dom, "ai.onnx.ml") && ver && ver->varint == 3)
            *has_ml_opset = 1;
    }
    const PbField *g = pb_find(model, mc, 7);
    if (!g) return -1;
    return pb_parse(g->bytes, g->len, graph, max_graph);
}

int main(void) {
    /* ---------- 1. GOSS unit ---------- */
    {
        int n = 1000;
        double *grad = malloc(n * 8);
        MlRng rng; ml_rng_seed(&rng, 7);
        for (int i = 0; i < n; i++) grad[i] = ml_rng_normal(&rng);
        int *idx = malloc(n * 4); double *w = malloc(n * 8);
        int cnt = ml_goss_sample(grad, n, 0.2, 0.1, &rng, idx, w);
        check("goss count = 30% of n", cnt == 300, cnt);
        /* top 200 must be the 200 largest |grad| */
        double thresh = 1e300;
        for (int t = 0; t < 200; t++)
            if (fabs(grad[idx[t]]) < thresh) thresh = fabs(grad[idx[t]]);
        int *seen = calloc(n, 4);
        for (int t = 0; t < cnt; t++) seen[idx[t]] = 1;
        int top_ok = 1;
        for (int i = 0; i < n; i++)
            if (!seen[i] && fabs(grad[i]) > thresh) top_ok = 0;
        check("goss keeps largest-|grad| rows", top_ok, thresh);
        double wamp = w[200];
        int w_ok = 1;
        for (int t = 0; t < 200; t++) if (w[t] != 1.0) w_ok = 0;
        for (int t = 200; t < cnt; t++)
            if (fabs(w[t] - 8.0) > 1e-12) w_ok = 0; /* (1-.2)/.1 */
        check("goss weights 1 and (1-top)/other=8", w_ok, wamp);
        /* seed reproducible */
        int *idx2 = malloc(n * 4); double *w2 = malloc(n * 8);
        MlRng rng2; ml_rng_seed(&rng2, 7);
        /* rng was consumed by grad generation; reseed both paths */
        MlRng ra, rb; ml_rng_seed(&ra, 99); ml_rng_seed(&rb, 99);
        int ca = ml_goss_sample(grad, n, 0.2, 0.1, &ra, idx, w);
        int cb = ml_goss_sample(grad, n, 0.2, 0.1, &rb, idx2, w2);
        check("goss seed reproducible",
              ca == cb && memcmp(idx, idx2, ca * 4) == 0, ca);
        int call = ml_goss_sample(grad, n, 0.6, 0.5, &ra, idx, w);
        check("goss top+other>=1 selects all", call == n, call);
        free(grad); free(idx); free(w); free(idx2); free(w2); free(seen);
    }

    /* ---------- 2. GOSS GBM vs full ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 42);
        int n = 8000, d = 6, nte = 2000;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xte = malloc((size_t)nte * d * 8), *yte = malloc(nte * 8);
        for (int i = 0; i < n + nte; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xte[(size_t)(i - n) * d];
            for (int j = 0; j < d; j++) x[j] = unif(&rng, -2, 2);
            double v = 4 * sin(2.5 * x[0]) + x[1] * x[1] - 0.5 * x[2] +
                       x[3] * x[4] + 0.3 * ml_rng_normal(&rng);
            if (i < n) y[i] = v; else yte[i - n] = v;
        }
        double *pred = malloc(nte * 8);
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 200; cfg.learning_rate = 0.08; cfg.max_depth = 6;
        clock_t t0 = clock();
        MlRng r1; ml_rng_seed(&r1, 1);
        MlHistGbm *full = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                    NULL, NULL, 0, &r1);
        double t_full = (double)(clock() - t0) / CLOCKS_PER_SEC;
        ml_hist_gbm_predict(full, Xte, nte, pred);
        double r2_full = local_r2(yte, pred, nte);

        cfg.goss = 1; cfg.goss_top_rate = 0.2; cfg.goss_other_rate = 0.1;
        t0 = clock();
        MlRng r2; ml_rng_seed(&r2, 1);
        MlHistGbm *goss = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                    NULL, NULL, 0, &r2);
        double t_goss = (double)(clock() - t0) / CLOCKS_PER_SEC;
        ml_hist_gbm_predict(goss, Xte, nte, pred);
        double r2_goss = local_r2(yte, pred, nte);
        printf("      goss rows/tree 30%%, time full %.2fs goss %.2fs\n",
               t_full, t_goss);
        check("goss R2 close to full (30% rows)",
              r2_goss > r2_full - 0.03 && r2_goss > 0.85, r2_goss);
        printf("      (full R2 %.4f)\n", r2_full);
        /* subsample ignored under GOSS: identical predictions */
        cfg.subsample = 0.5;
        MlRng r3; ml_rng_seed(&r3, 1);
        MlHistGbm *goss2 = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r3);
        double *pred2 = malloc(nte * 8);
        ml_hist_gbm_predict(goss, Xte, nte, pred);
        ml_hist_gbm_predict(goss2, Xte, nte, pred2);
        double md = 0;
        for (int i = 0; i < nte; i++)
            if (fabs(pred[i] - pred2[i]) > md) md = fabs(pred[i] - pred2[i]);
        check("goss ignores subsample (identical)", md == 0, md);
        ml_hist_gbm_free(full); ml_hist_gbm_free(goss); ml_hist_gbm_free(goss2);
        free(X); free(y); free(Xte); free(yte); free(pred); free(pred2);
    }

    /* ---------- 3. EFB standalone ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 5);
        int n = 3000;
        int groups[3] = {10, 8, 6};
        int d = 10 + 8 + 6 + 2;
        double *X = calloc((size_t)n * d, 8);
        int *cat = malloc((size_t)n * 3 * 4);
        for (int i = 0; i < n; i++) {
            int off = 0;
            for (int g = 0; g < 3; g++) {
                int c = ml_rng_int(&rng, groups[g]);
                cat[i * 3 + g] = c;
                X[(size_t)i * d + off + c] = 1.0;
                off += groups[g];
            }
            X[(size_t)i * d + 24] = ml_rng_normal(&rng);
            X[(size_t)i * d + 25] = ml_rng_normal(&rng);
        }
        MlEfb *e = ml_efb_fit(X, n, d, 0.0);
        int nb = ml_efb_n_bundles(e);
        check("efb bundles 26 -> 5 features", nb == 5, nb);
        double *out = malloc((size_t)n * nb * 8);
        ml_efb_transform(e, X, n, out);
        /* each category maps to one consistent encoded value in its
         * own unit interval, distinct across categories (offset
         * order is greedy assignment order, not feature index) */
        int rec_ok = 1;
        int boff[3] = {0, 10, 18};
        double enc_map[3][10];
        for (int g = 0; g < 3; g++)
            for (int c = 0; c < 10; c++) enc_map[g][c] = -1;
        for (int i = 0; i < n && rec_ok; i++) {
            for (int g = 0; g < 3; g++) {
                int b = ml_efb_bundle_of(e, boff[g]);
                double v = out[(size_t)i * nb + b];
                int c = cat[i * 3 + g];
                if (enc_map[g][c] < 0) enc_map[g][c] = v;
                else if (enc_map[g][c] != v) rec_ok = 0;
                if (v <= 0) rec_ok = 0;
            }
            if (out[(size_t)i * nb + ml_efb_bundle_of(e, 24)] !=
                X[(size_t)i * d + 24]) rec_ok = 0;
        }
        for (int g = 0; g < 3 && rec_ok; g++)
            for (int a = 0; a < groups[g]; a++)
                for (int b2 = a + 1; b2 < groups[g]; b2++)
                    if (floor(enc_map[g][a]) == floor(enc_map[g][b2]))
                        rec_ok = 0; /* intervals must be disjoint */
        check("efb encoding recoverable, dense passthrough", rec_ok, nb);
        ml_efb_free(e); free(out);

        /* conflict tolerance: two sparse features overlapping 5% */
        int n2 = 2000, d2 = 2;
        double *X2 = calloc((size_t)n2 * d2, 8);
        for (int i = 0; i < n2; i++) {
            if (i < 400) X2[(size_t)i * d2] = 1.0;          /* 20% */
            if (i >= 300 && i < 700) X2[(size_t)i * d2 + 1] = 2.0;
        } /* overlap 100/2000 = 5% */
        MlEfb *e0 = ml_efb_fit(X2, n2, d2, 0.0);
        MlEfb *e1 = ml_efb_fit(X2, n2, d2, 0.10);
        check("efb conflict>tol not bundled", ml_efb_n_bundles(e0) == 2,
              ml_efb_n_bundles(e0));
        check("efb conflict<=tol bundled", ml_efb_n_bundles(e1) == 1,
              ml_efb_n_bundles(e1));
        ml_efb_free(e0); ml_efb_free(e1); free(X2);
        free(X); free(cat);
    }

    /* ---------- 4. EFB inside GBM ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 11);
        int n = 6000, nte = 2000;
        int groups[3] = {10, 8, 6};
        int d = 26;
        double *X = calloc((size_t)n * d, 8), *y = malloc(n * 8);
        double *Xte = calloc((size_t)nte * d, 8), *yte = malloc(nte * 8);
        double eff[24];
        for (int j = 0; j < 24; j++) eff[j] = unif(&rng, -2, 2);
        for (int i = 0; i < n + nte; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xte[(size_t)(i - n) * d];
            double v = 0;
            int off = 0;
            for (int g = 0; g < 3; g++) {
                int c = ml_rng_int(&rng, groups[g]);
                x[off + c] = 1.0;
                v += eff[off + c];
                off += groups[g];
            }
            x[24] = ml_rng_normal(&rng);
            x[25] = ml_rng_normal(&rng);
            v += 1.5 * x[24] - x[25] * x[25] + 0.3 * ml_rng_normal(&rng);
            if (i < n) y[i] = v; else yte[i - n] = v;
        }
        double *pred = malloc(nte * 8);
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 300; cfg.learning_rate = 0.08; cfg.max_depth = 6;
        MlRng r1; ml_rng_seed(&r1, 2);
        MlHistGbm *plain = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                     NULL, NULL, 0, &r1);
        ml_hist_gbm_predict(plain, Xte, nte, pred);
        double r2_plain = local_r2(yte, pred, nte);
        cfg.efb = 1;
        MlRng r2; ml_rng_seed(&r2, 2);
        MlHistGbm *bundled = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                       NULL, NULL, 0, &r2);
        ml_hist_gbm_predict(bundled, Xte, nte, pred);
        double r2_efb = local_r2(yte, pred, nte);
        int nb = ml_hist_gbm_n_bundled_features(bundled);
        printf("      efb bundled %d -> %d, plain R2 %.4f\n", d, nb, r2_plain);
        check("efb GBM features reduced", nb == 5, nb);
        check("efb GBM R2 close to plain",
              r2_efb > r2_plain - 0.02 && r2_efb > 0.85, r2_efb);
        double *imp = malloc(d * 8);
        ml_hist_gbm_feature_importance(bundled, imp);
        double isum = 0;
        for (int j = 0; j < d; j++) isum += imp[j];
        check("efb importance length d, sums to 1",
              fabs(isum - 1.0) < 1e-9, isum);
        check("efb model ONNX export refused",
              ml_hist_gbm_export_onnx(bundled, "/tmp/efb.onnx") == -1, 0);
        ml_hist_gbm_free(plain); ml_hist_gbm_free(bundled);
        free(X); free(y); free(Xte); free(yte); free(pred); free(imp);
    }

    /* ---------- 5. ONNX GBM regressor (NaN + categorical) ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 21);
        int n = 3000, d = 5, nte = 500;
        double *X = malloc((size_t)n * d * 8), *y = malloc(n * 8);
        double *Xte = malloc((size_t)nte * d * 8);
        for (int i = 0; i < n + nte; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xte[(size_t)(i - n) * d];
            for (int j = 0; j < 4; j++) x[j] = unif(&rng, -2, 2);
            x[4] = ml_rng_int(&rng, 4); /* categorical code */
            if (ml_rng_uniform(&rng) < 0.1) x[1] = NAN;
            if (i < n)
                y[i] = 3 * sin(2 * x[0]) + (isnan(x[1]) ? 1.0 : x[1]) +
                       (x[4] == 2 ? 2.0 : 0.0) + 0.2 * ml_rng_normal(&rng);
        }
        int cat[5] = {0, 0, 0, 0, 1};
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 60; cfg.categorical = cat;
        MlRng r1; ml_rng_seed(&r1, 3);
        MlHistGbm *m = ml_hist_gbm_regressor_fit(X, y, n, d, &cfg,
                                                 NULL, NULL, 0, &r1);
        const char *path = "/tmp/libml_gbm_reg.onnx";
        int rc = ml_hist_gbm_export_onnx(m, path);
        check("onnx gbm regressor export rc", rc == 0, rc);
        unsigned char *buf = NULL;
        PbField graph[64];
        long long ir; int has_ml;
        int gc = parse_graph(path, &buf, graph, 64, &ir, &has_ml);
        check("onnx ir_version=8, ai.onnx.ml opset 3",
              gc > 0 && ir == 8 && has_ml, (double)ir);
        const PbField *nodef = pb_find(graph, gc, 1);
        PbField node[64];
        int ncnt = nodef ? pb_parse(nodef->bytes, nodef->len, node, 64) : -1;
        const PbField *op = pb_find(node, ncnt, 4);
        const PbField *dom = pb_find(node, ncnt, 7);
        check("onnx op TreeEnsembleRegressor in ai.onnx.ml",
              pb_str_eq(op, "TreeEnsembleRegressor") &&
              pb_str_eq(dom, "ai.onnx.ml"), ncnt);
        double *pred = malloc(nte * 8);
        ml_hist_gbm_predict(m, Xte, nte, pred);
        double md = simulate_tree_ensemble(node, ncnt, Xte, nte, d, 1,
                                           pred, 0);
        check("onnx simulated == C predict (float32)", md < 1e-4, md);
        free(buf); free(pred);
        ml_hist_gbm_free(m);
        free(X); free(y); free(Xte);
    }

    /* ---------- 6. ONNX GBM classifier ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 31);
        int n = 3000, d = 4, K = 3, nte = 500;
        double *X = malloc((size_t)n * d * 8);
        int *y = malloc(n * 4);
        double *Xte = malloc((size_t)nte * d * 8);
        for (int i = 0; i < n + nte; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xte[(size_t)(i - n) * d];
            int c = ml_rng_int(&rng, K);
            for (int j = 0; j < d; j++)
                x[j] = (c - 1) * 1.5 + ml_rng_normal(&rng);
            if (i < n) y[i] = c;
        }
        MlHistGbmConfig cfg = ml_hist_gbm_default_config();
        cfg.n_estimators = 40;
        MlRng r1; ml_rng_seed(&r1, 4);
        MlHistGbm *m = ml_hist_gbm_classifier_fit(X, y, n, d, K, &cfg,
                                                  NULL, NULL, 0, &r1);
        const char *path = "/tmp/libml_gbm_clf.onnx";
        int rc = ml_hist_gbm_export_onnx(m, path);
        unsigned char *buf = NULL;
        PbField graph[64];
        long long ir; int has_ml;
        int gc = parse_graph(path, &buf, graph, 64, &ir, &has_ml);
        const PbField *nodef = pb_find(graph, gc, 1);
        PbField node[64];
        int ncnt = nodef ? pb_parse(nodef->bytes, nodef->len, node, 64) : -1;
        const PbField *op = pb_find(node, ncnt, 4);
        int found;
        long long post = attr_int(node, ncnt, "post_transform", &found);
        check("onnx TreeEnsembleClassifier SOFTMAX",
              rc == 0 && pb_str_eq(op, "TreeEnsembleClassifier") &&
              found && post == 1, (double)post);
        double *proba = malloc((size_t)nte * K * 8);
        ml_hist_gbm_predict_proba(m, Xte, nte, proba);
        double md = simulate_tree_ensemble(node, ncnt, Xte, nte, d, K,
                                           proba, 1);
        check("onnx clf simulated proba == C (float32)", md < 1e-4, md);
        free(buf); free(proba);
        ml_hist_gbm_free(m);
        free(X); free(y); free(Xte);
    }

    /* ---------- 7. ONNX MLP ---------- */
    {
        MlRng rng; ml_rng_seed(&rng, 41);
        int n = 800, d = 3, nte = 200;
        double *X = malloc((size_t)n * d * 8);
        int *y = malloc(n * 4);
        double *Xte = malloc((size_t)nte * d * 8);
        for (int i = 0; i < n + nte; i++) {
            double *x = i < n ? &X[(size_t)i * d] : &Xte[(size_t)(i - n) * d];
            for (int j = 0; j < d; j++) x[j] = ml_rng_normal(&rng);
            if (i < n) y[i] = (x[0] + x[1] > 0) ? 1 : 0;
        }
        int hidden[2] = {8, 6};
        MlMlpConfig cfg = {hidden, 2, 0.05, 300, 0.0, 123};
        MlMlp *m = ml_mlp_classifier_fit(X, y, n, d, 2, &cfg);
        const char *path = "/tmp/libml_mlp.onnx";
        int rc = ml_mlp_export_onnx(m, path);
        unsigned char *buf = NULL;
        PbField graph[128];
        long long ir; int has_ml;
        int gc = parse_graph(path, &buf, graph, 128, &ir, &has_ml);
        /* collect op types + initializers W0,b0,W1,b1,W2,b2 */
        char ops[512] = "";
        float *W[3] = {0}, *B[3] = {0};
        int dims_w[3][2] = {{0}}; (void)dims_w;
        for (int i = 0; i < gc; i++) {
            if (graph[i].field == 1) {
                PbField node[32];
                int ncnt = pb_parse(graph[i].bytes, graph[i].len, node, 32);
                const PbField *op = pb_find(node, ncnt, 4);
                if (op) {
                    strncat(ops, (const char *)op->bytes, op->len);
                    strcat(ops, ",");
                }
            } else if (graph[i].field == 5) {
                PbField t[16];
                int tc = pb_parse(graph[i].bytes, graph[i].len, t, 16);
                const PbField *nm = pb_find(t, tc, 8);
                const PbField *fd = pb_find(t, tc, 4);
                const PbField *dm = pb_find(t, tc, 1);
                if (!nm || !fd || !dm || nm->len != 2) continue;
                int layer = nm->bytes[1] - '0';
                if (layer < 0 || layer > 2) continue;
                float *dst = malloc(fd->len);
                memcpy(dst, fd->bytes, fd->len);
                if (nm->bytes[0] == 'W') {
                    W[layer] = dst;
                    /* dims packed varints */
                    const unsigned char *p = dm->bytes;
                    size_t pos = 0;
                    for (int q = 0; q < 2; q++) {
                        unsigned long long v = 0; int shift = 0;
                        while (pos < dm->len) {
                            unsigned char ch = p[pos++];
                            v |= (unsigned long long)(ch & 0x7f) << shift;
                            shift += 7;
                            if (!(ch & 0x80)) break;
                        }
                        dims_w[layer][q] = (int)v;
                    }
                } else B[layer] = dst;
            }
        }
        check("onnx mlp ops Gemm,Tanh,Gemm,Tanh,Gemm,Softmax",
              rc == 0 && strcmp(ops, "Gemm,Tanh,Gemm,Tanh,Gemm,Softmax,") == 0,
              gc);
        /* simulate */
        double *proba = malloc((size_t)nte * 2 * 8);
        ml_mlp_predict_proba(m, Xte, nte, proba);
        double md = 0;
        int widths[4] = {d, 8, 6, 2};
        for (int r = 0; r < nte; r++) {
            double h[16], h2[16];
            for (int j = 0; j < d; j++) h[j] = Xte[(size_t)r * d + j];
            for (int l = 0; l < 3; l++) {
                for (int o = 0; o < widths[l + 1]; o++) {
                    double s = B[l][o];
                    for (int i2 = 0; i2 < widths[l]; i2++)
                        s += h[i2] * W[l][(size_t)i2 * widths[l + 1] + o];
                    h2[o] = (l < 2) ? tanh(s) : s;
                }
                memcpy(h, h2, sizeof h);
            }
            double mx = h[0] > h[1] ? h[0] : h[1];
            double e0 = exp(h[0] - mx), e1 = exp(h[1] - mx);
            double p0 = e0 / (e0 + e1), p1 = e1 / (e0 + e1);
            double dd = fabs(p0 - proba[r * 2]) > fabs(p1 - proba[r * 2 + 1])
                            ? fabs(p0 - proba[r * 2])
                            : fabs(p1 - proba[r * 2 + 1]);
            if (dd > md) md = dd;
        }
        check("onnx mlp simulated proba == C (float32)", md < 1e-4, md);
        for (int l = 0; l < 3; l++) { free(W[l]); free(B[l]); }
        free(buf); free(proba);
        ml_mlp_free(m);
        free(X); free(y); free(Xte);
    }

    printf("%s (%d failures)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
