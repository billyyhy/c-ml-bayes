/* onnx.c - ONNX export with hand-written protobuf encoding.
 * No external dependency. See libml.h for the support matrix.
 *
 * Protobuf wire format recap: each field is a varint tag
 * (field_number<<3 | wire_type); wire 0 = varint, 2 = length-
 * delimited, 5 = 32-bit. Repeated numeric attribute/tensor fields
 * are written packed (one length-delimited field), which protobuf
 * parsers accept for [packed=true] fields in onnx.proto.
 *
 * ONNX field numbers used (onnx.proto):
 *   ModelProto: ir_version 1, producer_name 2, graph 7, opset_import 8
 *   OperatorSetIdProto: domain 1, version 2
 *   GraphProto: node 1, name 2, initializer 5, input 11, output 12
 *   NodeProto: input 1, output 2, name 3, op_type 4, attribute 5,
 *              domain 7
 *   AttributeProto: name 1, f 2, i 3, s 4, floats 7, ints 8, type 20
 *     AttributeType: FLOAT 1, INT 2, STRING 3, FLOATS 7, INTS 8
 *   TensorProto: dims 1, data_type 2, float_data 4, name 8
 *     DataType FLOAT = 1
 *   ValueInfoProto: name 1, type 2
 *   TypeProto: tensor_type 1; Tensor: elem_type 1, shape 2
 *   TensorShapeProto: dim 1; Dimension: dim_value 1, dim_param 2
 */
#include "model_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- growable byte buffer ---------------- */
typedef struct { unsigned char *buf; size_t len, cap; int oom; } Buf;

static void buf_put(Buf *b, const void *data, size_t n) {
    if (b->oom) return;
    if (b->len + n > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->len + n) cap *= 2;
        unsigned char *nb = realloc(b->buf, cap);
        if (!nb) { b->oom = 1; return; }
        b->buf = nb; b->cap = cap;
    }
    memcpy(b->buf + b->len, data, n);
    b->len += n;
}
static void buf_varint(Buf *b, unsigned long long v) {
    unsigned char tmp[10];
    int n = 0;
    do {
        tmp[n] = (unsigned char)(v & 0x7f);
        v >>= 7;
        if (v) tmp[n] |= 0x80;
        n++;
    } while (v);
    buf_put(b, tmp, (size_t)n);
}
static void buf_tag(Buf *b, int field, int wire) {
    buf_varint(b, ((unsigned long long)field << 3) | (unsigned)wire);
}
static void buf_int_field(Buf *b, int field, long long v) {
    buf_tag(b, field, 0);
    buf_varint(b, (unsigned long long)v);
}
static void buf_bytes_field(Buf *b, int field, const void *data, size_t n) {
    buf_tag(b, field, 2);
    buf_varint(b, n);
    buf_put(b, data, n);
}
static void buf_str_field(Buf *b, int field, const char *s) {
    buf_bytes_field(b, field, s, strlen(s));
}
static void buf_msg_field(Buf *b, int field, const Buf *msg) {
    buf_bytes_field(b, field, msg->buf, msg->len);
    if (msg->oom) b->oom = 1;
}
static void buf_float32(Buf *b, float f) {
    unsigned char tmp[4];
    memcpy(tmp, &f, 4); /* little-endian hosts; ONNX raw float fields
                           are defined little-endian on the wire via
                           fixed32, and all supported targets are LE */
    buf_put(b, tmp, 4);
}

/* AttributeProto builders */
static void attr_ints(Buf *node, const char *name,
                      const long long *vals, int n) {
    Buf a = {0}, packed = {0};
    buf_str_field(&a, 1, name);
    for (int i = 0; i < n; i++) buf_varint(&packed, (unsigned long long)vals[i]);
    buf_msg_field(&a, 8, &packed);          /* ints, packed */
    buf_int_field(&a, 20, 8);               /* type = INTS */
    buf_msg_field(node, 5, &a);
    free(a.buf); free(packed.buf);
}
static void attr_floats(Buf *node, const char *name,
                        const float *vals, int n) {
    Buf a = {0}, packed = {0};
    buf_str_field(&a, 1, name);
    for (int i = 0; i < n; i++) buf_float32(&packed, vals[i]);
    buf_msg_field(&a, 7, &packed);          /* floats, packed */
    buf_int_field(&a, 20, 7);               /* type = FLOATS */
    buf_msg_field(node, 5, &a);
    free(a.buf); free(packed.buf);
}
static void attr_int(Buf *node, const char *name, long long v) {
    Buf a = {0};
    buf_str_field(&a, 1, name);
    buf_int_field(&a, 3, v);                /* i */
    buf_int_field(&a, 20, 2);               /* type = INT */
    buf_msg_field(node, 5, &a);
    free(a.buf);
}

/* ValueInfoProto: name + tensor type (elem_type, dims; dim<0 = "N") */
static void value_info(Buf *graph, int field, const char *name,
                       int elem_type, const long long *dims, int ndims) {
    Buf vi = {0}, type = {0}, tensor = {0}, shape = {0};
    for (int i = 0; i < ndims; i++) {
        Buf dim = {0};
        if (dims[i] < 0) buf_str_field(&dim, 2, "N");
        else buf_int_field(&dim, 1, dims[i]);
        buf_msg_field(&shape, 1, &dim);
        free(dim.buf);
    }
    buf_int_field(&tensor, 1, elem_type);
    buf_msg_field(&tensor, 2, &shape);
    buf_msg_field(&type, 1, &tensor);
    buf_str_field(&vi, 1, name);
    buf_msg_field(&vi, 2, &type);
    buf_msg_field(graph, field, &vi);
    free(vi.buf); free(type.buf); free(tensor.buf); free(shape.buf);
}

static int write_model(const char *path, const Buf *graph,
                       const char *domain2, long long version2) {
    if (graph->oom) return -1;
    Buf model = {0};
    buf_int_field(&model, 1, 8);            /* ir_version */
    buf_str_field(&model, 2, "libml");
    buf_msg_field(&model, 7, graph);
    {   /* opset_import: ai.onnx 13 */
        Buf op = {0};
        buf_int_field(&op, 2, 13);
        buf_msg_field(&model, 8, &op);
        free(op.buf);
    }
    if (domain2) {
        Buf op = {0};
        buf_str_field(&op, 1, domain2);
        buf_int_field(&op, 2, version2);
        buf_msg_field(&model, 8, &op);
        free(op.buf);
    }
    int rc = -1;
    if (!model.oom) {
        FILE *f = fopen(path, "wb");
        if (f) {
            rc = (fwrite(model.buf, 1, model.len, f) == model.len &&
                  fclose(f) == 0) ? 0 : -1;
        }
    }
    free(model.buf);
    return rc;
}

/* ---------------- GBM: ai.onnx.ml TreeEnsemble* ---------------- */
/* Node modes: BRANCH_LEQ 0, BRANCH_EQ 4, LEAF 6. */
int ml_hist_gbm_export_onnx(const MlHistGbm *m, const char *path) {
    if (!m || !path || m->n_trees <= 0) return -1;
    if (m->efb || m->cat_encoding) return -1; /* preprocessing not in graph */
    int K = m->trees_per_round;
    int total_nodes = 0, total_leaves = 0;
    for (int t = 0; t < m->n_trees; t++) {
        total_nodes += m->trees[t].n_nodes;
        for (int i = 0; i < m->trees[t].n_nodes; i++)
            if (m->trees[t].nodes[i].is_leaf) total_leaves++;
    }
    long long *treeids = malloc((size_t)total_nodes * sizeof(long long));
    long long *nodeids = malloc((size_t)total_nodes * sizeof(long long));
    long long *featids = malloc((size_t)total_nodes * sizeof(long long));
    long long *modes = malloc((size_t)total_nodes * sizeof(long long));
    long long *trueids = malloc((size_t)total_nodes * sizeof(long long));
    long long *falseids = malloc((size_t)total_nodes * sizeof(long long));
    long long *missing = malloc((size_t)total_nodes * sizeof(long long));
    float *values = malloc((size_t)total_nodes * sizeof(float));
    long long *t_tree = malloc((size_t)total_leaves * sizeof(long long));
    long long *t_node = malloc((size_t)total_leaves * sizeof(long long));
    long long *t_id = malloc((size_t)total_leaves * sizeof(long long));
    float *t_w = malloc((size_t)total_leaves * sizeof(float));
    if (!treeids || !nodeids || !featids || !modes || !trueids ||
        !falseids || !missing || !values || !t_tree || !t_node ||
        !t_id || !t_w) {
        free(treeids); free(nodeids); free(featids); free(modes);
        free(trueids); free(falseids); free(missing); free(values);
        free(t_tree); free(t_node); free(t_id); free(t_w);
        return -1;
    }
    int ni = 0, li = 0;
    for (int t = 0; t < m->n_trees; t++) {
        double w = m->lr * (m->tree_weights ? m->tree_weights[t] : 1.0);
        for (int i = 0; i < m->trees[t].n_nodes; i++, ni++) {
            const MlGbmNode *nd = &m->trees[t].nodes[i];
            treeids[ni] = t;
            nodeids[ni] = i;
            if (nd->is_leaf) {
                featids[ni] = 0; modes[ni] = 6; values[ni] = 0.0f;
                trueids[ni] = 0; falseids[ni] = 0; missing[ni] = 0;
                t_tree[li] = t; t_node[li] = i;
                t_id[li] = m->is_classifier ? (t % K) : 0;
                t_w[li] = (float)(w * nd->value);
                li++;
            } else {
                featids[ni] = nd->feature;
                trueids[ni] = nd->left;
                falseids[ni] = nd->right;
                if (nd->missing_only) {
                    /* NaN -> left via missing_tracks_true; every
                     * finite x > -inf goes right */
                    modes[ni] = 0; values[ni] = -INFINITY; missing[ni] = 1;
                } else if (nd->is_categorical) {
                    modes[ni] = 4; values[ni] = (float)nd->cat_code;
                    missing[ni] = nd->missing_go_left ? 1 : 0;
                } else {
                    modes[ni] = 0; values[ni] = (float)nd->threshold;
                    missing[ni] = nd->missing_go_left ? 1 : 0;
                }
            }
        }
    }

    Buf graph = {0}, node = {0};
    buf_str_field(&node, 1, "input");
    if (m->is_classifier) {
        buf_str_field(&node, 2, "label");
        buf_str_field(&node, 2, "probabilities");
        buf_str_field(&node, 4, "TreeEnsembleClassifier");
    } else {
        buf_str_field(&node, 2, "variable");
        buf_str_field(&node, 4, "TreeEnsembleRegressor");
    }
    attr_ints(&node, "nodes_treeids", treeids, total_nodes);
    attr_ints(&node, "nodes_nodeids", nodeids, total_nodes);
    attr_ints(&node, "nodes_featureids", featids, total_nodes);
    attr_floats(&node, "nodes_values", values, total_nodes);
    attr_ints(&node, "nodes_modes", modes, total_nodes);
    attr_ints(&node, "nodes_truenodeids", trueids, total_nodes);
    attr_ints(&node, "nodes_falsenodeids", falseids, total_nodes);
    attr_ints(&node, "nodes_missing_value_tracks_true", missing, total_nodes);
    if (m->is_classifier) {
        attr_ints(&node, "class_treeids", t_tree, total_leaves);
        attr_ints(&node, "class_nodeids", t_node, total_leaves);
        attr_ints(&node, "class_ids", t_id, total_leaves);
        attr_floats(&node, "class_weights", t_w, total_leaves);
        long long *labels = malloc((size_t)K * sizeof(long long));
        float *base = malloc((size_t)K * sizeof(float));
        if (!labels || !base) { free(labels); free(base); goto oom; }
        for (int k = 0; k < K; k++) {
            labels[k] = k;
            base[k] = (float)m->init_logits[k];
        }
        attr_ints(&node, "classlabels_int64s", labels, K);
        attr_floats(&node, "base_values", base, K);
        free(labels); free(base);
        attr_int(&node, "post_transform", 1); /* SOFTMAX */
    } else {
        attr_ints(&node, "target_treeids", t_tree, total_leaves);
        attr_ints(&node, "target_nodeids", t_node, total_leaves);
        attr_ints(&node, "target_ids", t_id, total_leaves);
        attr_floats(&node, "target_weights", t_w, total_leaves);
        float base = (float)m->init;
        attr_floats(&node, "base_values", &base, 1);
        attr_int(&node, "n_targets", 1);
        attr_int(&node, "aggregate_function", 1); /* SUM */
        attr_int(&node, "post_transform", 0);     /* NONE */
    }
    buf_str_field(&node, 7, "ai.onnx.ml");
    buf_msg_field(&graph, 1, &node);
    buf_str_field(&graph, 2, "libml_hist_gbm");
    {
        long long dims[2] = {-1, m->d};
        value_info(&graph, 11, "input", 1, dims, 2);
        if (m->is_classifier) {
            long long ld[1] = {-1};
            long long pd[2] = {-1, K};
            value_info(&graph, 12, "label", 7, ld, 1); /* INT64 */
            value_info(&graph, 12, "probabilities", 1, pd, 2);
        } else {
            long long od[2] = {-1, 1};
            value_info(&graph, 12, "variable", 1, od, 2);
        }
    }
    {
        int rc = write_model(path, &graph, "ai.onnx.ml", 3);
        free(graph.buf); free(node.buf);
        free(treeids); free(nodeids); free(featids); free(modes);
        free(trueids); free(falseids); free(missing); free(values);
        free(t_tree); free(t_node); free(t_id); free(t_w);
        return rc;
    }
oom:
    free(graph.buf); free(node.buf);
    free(treeids); free(nodeids); free(featids); free(modes);
    free(trueids); free(falseids); free(missing); free(values);
    free(t_tree); free(t_node); free(t_id); free(t_w);
    return -1;
}

/* ---------------- MLP: Gemm / Tanh / Softmax ---------------- */
static void initializer(Buf *graph, const char *name,
                        const double *data, int rows, int cols) {
    Buf t = {0}, packed = {0};
    long long dims[2] = {rows, cols};
    Buf dp = {0};
    for (int i = 0; i < 2; i++) buf_varint(&dp, (unsigned long long)dims[i]);
    buf_msg_field(&t, 1, &dp);              /* dims packed */
    buf_int_field(&t, 2, 1);                /* data_type FLOAT */
    for (int i = 0; i < rows * cols; i++) buf_float32(&packed, (float)data[i]);
    buf_msg_field(&t, 4, &packed);          /* float_data packed */
    buf_str_field(&t, 8, name);
    buf_msg_field(graph, 5, &t);
    free(t.buf); free(packed.buf); free(dp.buf);
}

int ml_mlp_export_onnx(const MlMlp *m, const char *path) {
    if (!m || !path || m->n_layers <= 0) return -1;
    Buf graph = {0};
    char prev[32] = "input";
    for (int l = 0; l < m->n_layers; l++) {
        char wname[32], bname[32], out[32];
        snprintf(wname, sizeof wname, "W%d", l);
        snprintf(bname, sizeof bname, "b%d", l);
        int last = (l == m->n_layers - 1);
        if (last)
            snprintf(out, sizeof out, "%s",
                     m->is_classifier ? "logits" : "output");
        else
            snprintf(out, sizeof out, "h%d", l);
        /* MlLinear W is (in,out), forward computes x@W + b: Gemm
         * with transB=0 matches directly. b stored (1,out). */
        initializer(&graph, wname, ml_data(m->layers[l].W),
                    m->layers[l].in, m->layers[l].out);
        initializer(&graph, bname, ml_data(m->layers[l].b),
                    1, m->layers[l].out);
        Buf node = {0};
        buf_str_field(&node, 1, prev);
        buf_str_field(&node, 1, wname);
        buf_str_field(&node, 1, bname);
        char gemm_out[32];
        if (last) snprintf(gemm_out, sizeof gemm_out, "%s", out);
        else snprintf(gemm_out, sizeof gemm_out, "g%d", l);
        buf_str_field(&node, 2, gemm_out);
        buf_str_field(&node, 4, "Gemm");
        buf_msg_field(&graph, 1, &node);
        free(node.buf);
        if (!last) {
            Buf tn = {0};
            buf_str_field(&tn, 1, gemm_out);
            buf_str_field(&tn, 2, out);
            buf_str_field(&tn, 4, "Tanh");
            buf_msg_field(&graph, 1, &tn);
            free(tn.buf);
        }
        snprintf(prev, sizeof prev, "%s", out);
    }
    if (m->is_classifier) {
        Buf sn = {0};
        buf_str_field(&sn, 1, "logits");
        buf_str_field(&sn, 2, "probabilities");
        buf_str_field(&sn, 4, "Softmax");
        attr_int(&sn, "axis", 1);
        buf_msg_field(&graph, 1, &sn);
        free(sn.buf);
    }
    buf_str_field(&graph, 2, "libml_mlp");
    {
        long long dims[2] = {-1, m->d};
        long long od[2] = {-1, m->out_dim};
        value_info(&graph, 11, "input", 1, dims, 2);
        value_info(&graph, 12,
                   m->is_classifier ? "probabilities" : "output",
                   1, od, 2);
    }
    int rc = write_model(path, &graph, NULL, 0);
    free(graph.buf);
    return rc;
}
