#include "plot.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

/* ---------- palettes (scientific figure style, 5-step sequential) --- */
static const char *PALETTES[4][5] = {
    {"#08306B", "#2171B5", "#6BAED6", "#C6DBEF", "#F7FBFF"}, /* blues */
    {"#1A1A40", "#4E4C8C", "#A77CA6", "#E7B6B6", "#FBEDEA"}, /* indigo-rose */
    {"#0F2A3D", "#23626E", "#4F9E96", "#E9BE55", "#F5F1E3"}, /* teal-gold */
    {"#3B0F3F", "#7A2E6B", "#C0567A", "#B5CF6B", "#F4F7D9"}  /* purple-pink-green */
};
const char *plot_palette_color(PlotPalette pal, int step) {
    if (pal < 0 || pal > 3) pal = PLOT_PALETTE_BLUES;
    if (step < 0) step = 0;
    if (step > 4) step = 4;
    return PALETTES[pal][step];
}

/* Categorical journal palettes: public ggsci colour values, for
 * unordered groups only (not magnitude). */
static const char *CAT_PALETTES[8][5] = {
    {"#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F"}, /* NPG */
    {"#2A6EBB", "#F0AB00", "#C50084", "#7D5CC6", "#E37222"}, /* BMJ */
    {"#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97"}, /* JAMA */
    {"#D51317", "#F39200", "#EFD500", "#95C11F", "#007B3D"}, /* Frontiers */
    {"#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F"}, /* Lancet Oncology */
    {"#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1"}, /* NEJM */
    {"#3B4992", "#EE0000", "#008B45", "#631879", "#008280"}, /* Science AAAS */
    {"#0073C2", "#EFC000", "#868686", "#CD534C", "#7AA6DC"}  /* JCO */
};
static const char *CAT_NAMES[8] = {
    "NPG", "BMJ", "JAMA", "Frontiers", "Lancet Oncology",
    "NEJM", "Science (AAAS)", "JCO"
};
const char *plot_categorical_color(PlotCategoricalPalette pal, int index) {
    if (pal < 0 || pal > 7) return NULL;
    int i = index % 5; if (i < 0) i += 5;
    return CAT_PALETTES[pal][i];
}
const char *plot_categorical_palette_name(PlotCategoricalPalette pal) {
    if (pal < 0 || pal > 7) return NULL;
    return CAT_NAMES[pal];
}

/* ---------- string buffer ---------- */
typedef struct { char *s; size_t len, cap; } Buf;
static void buf_put(Buf *b, const char *txt) {
    size_t n = strlen(txt);
    if (b->len + n + 1 > b->cap) {
        b->cap = (b->len + n + 1) * 2 + 1024;
        b->s = realloc(b->s, b->cap);
    }
    memcpy(b->s + b->len, txt, n + 1);
    b->len += n;
}
static void buf_fmt(Buf *b, const char *fmt, ...) {
    char tmp[4096];
    va_list ap; va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    buf_put(b, tmp);
}
static void buf_esc(Buf *b, const char *txt) {
    for (; txt && *txt; txt++) {
        switch (*txt) {
        case '&': buf_put(b, "&amp;"); break;
        case '<': buf_put(b, "&lt;"); break;
        case '>': buf_put(b, "&gt;"); break;
        case '"': buf_put(b, "&quot;"); break;
        default: { char c[2] = {*txt, 0}; buf_put(b, c); }
        }
    }
}
static char *xstrdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *r = malloc(n); memcpy(r, s, n); return r;
}
static double *xcopy(const double *a, int n) {
    if (!a || n <= 0) return NULL;
    double *r = malloc(sizeof(double) * n);
    memcpy(r, a, sizeof(double) * n); return r;
}
static char **xcopy_labels(const char *const *labels, int n) {
    if (!labels || n <= 0) return NULL;
    char **r = malloc(sizeof(char *) * n);
    for (int i = 0; i < n; i++) r[i] = xstrdup(labels[i] ? labels[i] : "");
    return r;
}

/* ---------- data model ---------- */
enum { IT_LINE, IT_SCATTER, IT_ERRORBAR, IT_BAND, IT_BAR, IT_GROUPED,
       IT_DIVERGING, IT_HIST, IT_HEATMAP, IT_BOX, IT_DENSITY };
typedef struct {
    int type, n, m, color, bins;
    int mode;          /* heatmap: 0 sequential, 1 diverging */
    int color_explicit;
    double limit;      /* diverging heatmap symmetric limit */
    double *x, *y, *z;
    int *counts;
    char *label;
    char **labels;  int nlabels;
    char **labels2; int nlabels2;
} Item;

struct PlotPanel {
    Plot *fig;
    int row, col, rows, cols, index;
    char *title, *xlabel, *ylabel;
    double xlo, xhi, ylo, yhi;
    int has_xlim, has_ylim, xlog, ylog, legend;
    int header;        /* -1 inherit figure, 0 off, 1 on */
    Item *items; int nitems, cap;
    int auto_color;
};
struct Plot {
    int w, h;
    char *title;
    PlotPalette pal;
    PlotCategoricalPalette cat_pal;
    int panel_header;
    PlotPanel **panels; int npanels, cap;
};

Plot *plot_create(int width, int height, const char *title) {
    Plot *p = calloc(1, sizeof *p);
    p->w = width > 0 ? width : 800;
    p->h = height > 0 ? height : 500;
    p->title = xstrdup(title);
    p->pal = PLOT_PALETTE_BLUES;
    p->cat_pal = PLOT_CAT_NONE;
    return p;
}
void plot_set_palette(Plot *p, PlotPalette pal) { if (p) p->pal = pal; }
void plot_set_categorical_palette(Plot *p, PlotCategoricalPalette pal) {
    if (p) p->cat_pal = (pal >= -1 && pal <= 7) ? pal : PLOT_CAT_NONE;
}
void plot_set_panel_header(Plot *p, int on) { if (p) p->panel_header = !!on; }
void plot_panel_set_header(PlotPanel *pn, int on) { if (pn) pn->header = !!on; }

PlotPanel *plot_add_panel(Plot *p, int row, int col, int rows, int cols,
                          const char *title) {
    PlotPanel *pn = calloc(1, sizeof *pn);
    pn->fig = p; pn->row = row; pn->col = col;
    pn->rows = rows > 0 ? rows : 1; pn->cols = cols > 0 ? cols : 1;
    pn->index = p->npanels;
    pn->header = -1;
    pn->title = xstrdup(title);
    if (p->npanels == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 4;
        p->panels = realloc(p->panels, sizeof(PlotPanel *) * p->cap);
    }
    p->panels[p->npanels++] = pn;
    return pn;
}
void plot_set_xlabel(PlotPanel *pn, const char *l) { free(pn->xlabel); pn->xlabel = xstrdup(l); }
void plot_set_ylabel(PlotPanel *pn, const char *l) { free(pn->ylabel); pn->ylabel = xstrdup(l); }
void plot_set_xlim(PlotPanel *pn, double lo, double hi) { pn->xlo = lo; pn->xhi = hi; pn->has_xlim = 1; }
void plot_set_ylim(PlotPanel *pn, double lo, double hi) { pn->ylo = lo; pn->yhi = hi; pn->has_ylim = 1; }
void plot_set_xlog(PlotPanel *pn, int on) { pn->xlog = !!on; }
void plot_set_ylog(PlotPanel *pn, int on) { pn->ylog = !!on; }
void plot_set_legend(PlotPanel *pn, int on) { pn->legend = !!on; }

static Item *add_item(PlotPanel *pn, int type, int color) {
    if (pn->nitems == pn->cap) {
        pn->cap = pn->cap ? pn->cap * 2 : 8;
        pn->items = realloc(pn->items, sizeof(Item) * pn->cap);
    }
    Item *it = &pn->items[pn->nitems++];
    memset(it, 0, sizeof *it);
    it->type = type;
    it->color_explicit = color >= 0;
    it->color = color >= 0 ? color : pn->auto_color++;
    return it;
}
void plot_line(PlotPanel *pn, const double *x, const double *y, int n,
               const char *label, int color) {
    Item *it = add_item(pn, IT_LINE, color);
    it->x = xcopy(x, n); it->y = xcopy(y, n); it->n = n;
    it->label = xstrdup(label);
}
void plot_scatter(PlotPanel *pn, const double *x, const double *y, int n,
                  const char *label, int color) {
    Item *it = add_item(pn, IT_SCATTER, color);
    it->x = xcopy(x, n); it->y = xcopy(y, n); it->n = n;
    it->label = xstrdup(label);
}
void plot_errorbar(PlotPanel *pn, const double *x, const double *y,
                   const double *err, int n, const char *label, int color) {
    Item *it = add_item(pn, IT_ERRORBAR, color);
    it->x = xcopy(x, n); it->y = xcopy(y, n); it->z = xcopy(err, n);
    it->n = n; it->label = xstrdup(label);
}
void plot_ci_band(PlotPanel *pn, const double *x, const double *lo,
                  const double *hi, int n, int color) {
    Item *it = add_item(pn, IT_BAND, color >= 0 ? color : 3);
    it->x = xcopy(x, n); it->y = xcopy(lo, n); it->z = xcopy(hi, n); it->n = n;
}
void plot_bar(PlotPanel *pn, const char *const *labels, const double *v,
              int n, int color) {
    Item *it = add_item(pn, IT_BAR, color);
    it->y = xcopy(v, n); it->n = n;
    it->labels = xcopy_labels(labels, n); it->nlabels = n;
}
void plot_grouped_bar(PlotPanel *pn, const char *const *cats, int ncat,
                      const char *const *series, const double *v, int nser) {
    Item *it = add_item(pn, IT_GROUPED, 0);
    it->y = xcopy(v, ncat * nser); it->n = ncat; it->m = nser;
    it->labels = xcopy_labels(cats, ncat); it->nlabels = ncat;
    it->labels2 = xcopy_labels(series, nser); it->nlabels2 = nser;
}
void plot_diverging_bar(PlotPanel *pn, const char *const *labels,
                        const double *v, int n) {
    Item *it = add_item(pn, IT_DIVERGING, 0);
    it->y = xcopy(v, n); it->n = n;
    it->labels = xcopy_labels(labels, n); it->nlabels = n;
}
void plot_density(PlotPanel *pn, const double *data, int n,
                  const char *label, int color) {
    Item *it = add_item(pn, IT_DENSITY, color);
    it->x = xcopy(data, n); it->n = n; it->label = xstrdup(label);
}
void plot_histogram(PlotPanel *pn, const double *data, int n, int bins,
                    int color) {
    Item *it = add_item(pn, IT_HIST, color);
    it->x = xcopy(data, n); it->n = n; it->bins = bins > 0 ? bins : 20;
}
void plot_heatmap(PlotPanel *pn, const double *mat, int rows, int cols,
                  const char *const *rl, const char *const *cl) {
    Item *it = add_item(pn, IT_HEATMAP, 0);
    it->x = xcopy(mat, rows * cols); it->n = rows; it->m = cols;
    it->labels = xcopy_labels(rl, rows); it->nlabels = rl ? rows : 0;
    it->labels2 = xcopy_labels(cl, cols); it->nlabels2 = cl ? cols : 0;
}
void plot_heatmap_diverging(PlotPanel *pn, const double *mat, int rows,
                            int cols, const char *const *rl,
                            const char *const *cl, double limit) {
    plot_heatmap(pn, mat, rows, cols, rl, cl);
    Item *it = &pn->items[pn->nitems - 1];
    it->mode = 1; it->limit = limit;
}
void plot_box(PlotPanel *pn, const char *const *labels, const double *data,
              const int *counts, int ng) {
    Item *it = add_item(pn, IT_BOX, 1);
    int tot = 0; for (int i = 0; i < ng; i++) tot += counts[i];
    it->x = xcopy(data, tot); it->n = ng;
    it->counts = malloc(sizeof(int) * ng);
    memcpy(it->counts, counts, sizeof(int) * ng);
    it->labels = xcopy_labels(labels, ng); it->nlabels = ng;
}

static void free_labels(char **l, int n) {
    if (!l) return;
    for (int i = 0; i < n; i++) free(l[i]);
    free(l);
}
void plot_free(Plot *p) {
    if (!p) return;
    for (int i = 0; i < p->npanels; i++) {
        PlotPanel *pn = p->panels[i];
        for (int j = 0; j < pn->nitems; j++) {
            Item *it = &pn->items[j];
            free(it->x); free(it->y); free(it->z); free(it->counts);
            free(it->label);
            free_labels(it->labels, it->nlabels);
            free_labels(it->labels2, it->nlabels2);
        }
        free(pn->items); free(pn->title);
        free(pn->xlabel); free(pn->ylabel); free(pn);
    }
    free(p->panels); free(p->title); free(p);
}

/* ---------- scales & ticks ---------- */
double plot_map(double v, double lo, double hi, double a, double b, int log_scale) {
    if (log_scale) {
        if (v <= 0) v = lo > 0 ? lo : 1e-12;
        double lv = log10(v), llo = log10(lo), lhi = log10(hi);
        return a + (lv - llo) / (lhi - llo) * (b - a);
    }
    return a + (v - lo) / (hi - lo) * (b - a);
}
int plot_nice_ticks(double lo, double hi, int target, double *out, int max_out) {
    if (!(hi > lo) || max_out <= 0) { if (max_out > 0) out[0] = lo; return 1; }
    if (target < 2) target = 2;
    double raw = (hi - lo) / target;
    double mag = pow(10.0, floor(log10(raw)));
    double norm = raw / mag, step;
    if (norm < 1.5) step = mag;
    else if (norm < 3.5) step = 2 * mag;
    else if (norm < 7.5) step = 5 * mag;
    else step = 10 * mag;
    double start = ceil(lo / step) * step;
    int n = 0;
    for (double t = start; t <= hi + 1e-9 * step && n < max_out; t += step)
        out[n++] = t;
    if (n == 0) out[n++] = lo;
    return n;
}
static void fmt_num(char *dst, size_t sz, double v) {
    if (v == 0) { snprintf(dst, sz, "0"); return; }
    double a = fabs(v);
    if (a >= 10000 || a < 0.001) snprintf(dst, sz, "%.2g", v);
    else if (a >= 100) snprintf(dst, sz, "%.0f", v);
    else if (a >= 1) snprintf(dst, sz, "%.4g", v);
    else snprintf(dst, sz, "%.3g", v);
}

/* ---------- KDE ---------- */
static int cmp_d_fwd(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}
static double quantile_sorted(const double *s, int n, double q) {
    if (n == 1) return s[0];
    double pos = q * (n - 1);
    int i = (int)floor(pos);
    double f = pos - i;
    return s[i] * (1 - f) + s[i + 1 < n ? i + 1 : i] * f;
}
double plot_kde_bandwidth(const double *data, int n) {
    if (!data || n < 2) return 1.0;
    double mean = 0;
    for (int i = 0; i < n; i++) mean += data[i];
    mean /= n;
    double var = 0;
    for (int i = 0; i < n; i++) var += (data[i] - mean) * (data[i] - mean);
    double sd = sqrt(var / (n - 1));
    double *s = xcopy(data, n);
    qsort(s, n, sizeof(double), cmp_d_fwd);
    double iqr = quantile_sorted(s, n, 0.75) - quantile_sorted(s, n, 0.25);
    free(s);
    double scale = sd;
    if (iqr > 0) scale = fmin(sd, iqr / 1.34);
    if (!(scale > 0)) scale = sd > 0 ? sd : 1.0;
    double h = 0.9 * scale * pow((double)n, -0.2);
    return h > 0 ? h : 1.0;
}
double plot_kde_eval(const double *data, int n, double h, double x) {
    if (!data || n <= 0 || !(h > 0)) return 0;
    double sum = 0;
    for (int i = 0; i < n; i++) {
        double u = (x - data[i]) / h;
        sum += exp(-0.5 * u * u);
    }
    return sum / (n * h * sqrt(2 * 3.14159265358979323846));
}

/* ---------- rendering ---------- */
typedef struct { double x0, y0, x1, y1; } Rect; /* plot area */
static void text_el(Buf *b, double x, double y, const char *anchor,
                    int size, int bold, const char *fill, const char *txt) {
    buf_fmt(b, "<text x=\"%.1f\" y=\"%.1f\" text-anchor=\"%s\" font-size=\"%d\"%s fill=\"%s\">",
            x, y, anchor, size, bold ? " font-weight=\"bold\"" : "", fill);
    buf_esc(b, txt);
    buf_put(b, "</text>\n");
}
static int cmp_d(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return d < 0 ? -1 : d > 0 ? 1 : 0;
}
static double quantile(const double *sorted, int n, double q) {
    if (n == 1) return sorted[0];
    double pos = q * (n - 1);
    int i = (int)floor(pos);
    double f = pos - i;
    return sorted[i] * (1 - f) + sorted[i + 1 < n ? i + 1 : i] * f;
}
static void hex_rgb(const char *hex, int *r, int *g, int *bl) {
    unsigned v = (unsigned)strtol(hex + 1, NULL, 16);
    *r = (v >> 16) & 255; *g = (v >> 8) & 255; *bl = v & 255;
}
/* sequential colour: t in [0,1], 0 = lightest step, 1 = darkest */
static void seq_color(PlotPalette pal, double t, char *dst, size_t sz) {
    if (t < 0) t = 0; if (t > 1) t = 1;
    double pos = (1 - t) * 4;
    int i = (int)floor(pos); if (i > 3) i = 3;
    double f = pos - i;
    int r1, g1, b1, r2, g2, b2;
    hex_rgb(PALETTES[pal][i], &r1, &g1, &b1);
    hex_rgb(PALETTES[pal][i + 1], &r2, &g2, &b2);
    snprintf(dst, sz, "#%02X%02X%02X",
             (int)lround(r1 + (r2 - r1) * f),
             (int)lround(g1 + (g2 - g1) * f),
             (int)lround(b1 + (b2 - b1) * f));
}

/* Mix hex colour toward white by frac (0 = colour, 1 = white). */
static void tint_color(const char *hex, double frac, char *dst, size_t sz) {
    int r, g, b; hex_rgb(hex, &r, &g, &b);
    snprintf(dst, sz, "#%02X%02X%02X",
             (int)lround(r + (255 - r) * frac),
             (int)lround(g + (255 - g) * frac),
             (int)lround(b + (255 - b) * frac));
}
/* Series colour: categorical palette if selected (cycle 5), else
 * sequential step (explicit steps 0..4; auto indices cycle 0..3 so
 * the near-white step stays a background/band colour). */
static const char *series_color(Plot *fig, int index, int explicit_) {
    if (fig->cat_pal != PLOT_CAT_NONE)
        return plot_categorical_color(fig->cat_pal, index);
    if (explicit_) return plot_palette_color(fig->pal, index);
    int i = index % 4; if (i < 0) i += 4;
    return plot_palette_color(fig->pal, i);
}
/* Diverging colour: t in [-1,1]; blue/teal -> white -> red. */
static void diverging_color(double t, char *dst, size_t sz) {
    static const int NEG[3] = {0x1F, 0x78, 0xB4};
    static const int MID[3] = {0xF7, 0xF7, 0xF7};
    static const int POS[3] = {0xD7, 0x30, 0x1F};
    if (t < -1) t = -1; if (t > 1) t = 1;
    const int *a = t < 0 ? NEG : MID;
    const int *b = t < 0 ? MID : POS;
    double f = t < 0 ? t + 1 : t;
    snprintf(dst, sz, "#%02X%02X%02X",
             (int)lround(a[0] + (b[0] - a[0]) * f),
             (int)lround(a[1] + (b[1] - a[1]) * f),
             (int)lround(a[2] + (b[2] - a[2]) * f));
}

static void panel_limits(PlotPanel *pn, double *xlo, double *xhi,
                         double *ylo, double *yhi) {
    double xl = 1e300, xh = -1e300, yl = 1e300, yh = -1e300;
    for (int j = 0; j < pn->nitems; j++) {
        Item *it = &pn->items[j];
        switch (it->type) {
        case IT_LINE: case IT_SCATTER:
            for (int i = 0; i < it->n; i++) {
                xl = fmin(xl, it->x[i]); xh = fmax(xh, it->x[i]);
                yl = fmin(yl, it->y[i]); yh = fmax(yh, it->y[i]);
            } break;
        case IT_ERRORBAR:
            for (int i = 0; i < it->n; i++) {
                xl = fmin(xl, it->x[i]); xh = fmax(xh, it->x[i]);
                yl = fmin(yl, it->y[i] - it->z[i]);
                yh = fmax(yh, it->y[i] + it->z[i]);
            } break;
        case IT_BAND:
            for (int i = 0; i < it->n; i++) {
                xl = fmin(xl, it->x[i]); xh = fmax(xh, it->x[i]);
                yl = fmin(yl, it->y[i]); yh = fmax(yh, it->z[i]);
            } break;
        case IT_BAR: case IT_GROUPED: case IT_BOX:
            xl = fmin(xl, -0.5); xh = fmax(xh, it->n - 0.5);
            yl = fmin(yl, 0);
            if (it->type == IT_BOX) {
                int tot = 0; for (int i = 0; i < it->n; i++) tot += it->counts[i];
                for (int i = 0; i < tot; i++) {
                    yl = fmin(yl, it->x[i]); yh = fmax(yh, it->x[i]);
                }
            } else {
                int tot = it->type == IT_GROUPED ? it->n * it->m : it->n;
                for (int i = 0; i < tot; i++) {
                    yl = fmin(yl, it->y[i]); yh = fmax(yh, it->y[i]);
                }
            } break;
        case IT_DIVERGING:
            xl = fmin(xl, 0); yl = fmin(yl, -0.5); yh = fmax(yh, it->n - 0.5);
            for (int i = 0; i < it->n; i++) {
                xl = fmin(xl, it->y[i]); xh = fmax(xh, it->y[i]);
            } break;
        case IT_HIST: {
            double mn = 1e300, mx = -1e300;
            for (int i = 0; i < it->n; i++) { mn = fmin(mn, it->x[i]); mx = fmax(mx, it->x[i]); }
            xl = fmin(xl, mn); xh = fmax(xh, mx);
            double bw = (mx - mn) / it->bins; if (bw <= 0) bw = 1;
            int *cnt = calloc(it->bins, sizeof(int));
            for (int i = 0; i < it->n; i++) {
                int b = (int)((it->x[i] - mn) / bw);
                if (b >= it->bins) b = it->bins - 1;
                if (b < 0) b = 0;
                cnt[b]++;
            }
            int mc = 0; for (int i = 0; i < it->bins; i++) mc = cnt[i] > mc ? cnt[i] : mc;
            free(cnt);
            yl = fmin(yl, 0); yh = fmax(yh, mc);
        } break;
        case IT_DENSITY: {
            double h = plot_kde_bandwidth(it->x, it->n);
            double mn = 1e300, mx = -1e300;
            for (int i = 0; i < it->n; i++) {
                mn = fmin(mn, it->x[i]); mx = fmax(mx, it->x[i]);
            }
            xl = fmin(xl, mn - 3 * h); xh = fmax(xh, mx + 3 * h);
            yl = fmin(yl, 0);
            for (int i = 0; i <= 80; i++) {
                double xv = mn - 3 * h + (mx - mn + 6 * h) * i / 80;
                yh = fmax(yh, plot_kde_eval(it->x, it->n, h, xv));
            }
        } break;
        default: break;
        }
    }
    if (xl > xh) { xl = 0; xh = 1; }
    if (yl > yh) { yl = 0; yh = 1; }
    double px = (xh - xl) * 0.04, py = (yh - yl) * 0.06;
    if (px == 0) px = 0.5;
    if (py == 0) py = 0.5;
    *xlo = pn->has_xlim ? pn->xlo : xl - px;
    *xhi = pn->has_xlim ? pn->xhi : xh + px;
    *ylo = pn->has_ylim ? pn->ylo : yl - py;
    *yhi = pn->has_ylim ? pn->yhi : yh + py;
    if (pn->xlog && *xlo <= 0) *xlo = pow(10, floor(log10(fmax(xl, 1e-12))));
    if (pn->ylog && *ylo <= 0) *ylo = pow(10, floor(log10(fmax(yl, 1e-12))));
}

static const char *DASHES[4] = {"", " stroke-dasharray=\"6 3\"",
                                " stroke-dasharray=\"2 3\"",
                                " stroke-dasharray=\"8 3 2 3\""};
static const double WIDTHS[4] = {2.2, 1.8, 1.5, 1.3};

static void render_heatmap(Buf *b, PlotPanel *pn, Item *it, Rect r) {
    double mn = 1e300, mx = -1e300;
    for (int i = 0; i < it->n * it->m; i++) {
        mn = fmin(mn, it->x[i]); mx = fmax(mx, it->x[i]);
    }
    double lim = it->limit > 0 ? it->limit : fmax(fabs(mn), fabs(mx));
    if (!(lim > 0)) lim = 1;
    double cw = (r.x1 - r.x0) / it->m, ch = (r.y1 - r.y0) / it->n;
    for (int i = 0; i < it->n; i++) {
        if (it->labels)
            text_el(b, r.x0 - 6, r.y0 + (i + 0.5) * ch + 4, "end", 11, 0,
                    "#333333", it->labels[i]);
        for (int j = 0; j < it->m; j++) {
            double v = it->x[i * it->m + j];
            char col[16];
            double t;
            if (it->mode == 1) {
                t = v / lim;
                diverging_color(t, col, sizeof col);
            } else {
                t = mx > mn ? (v - mn) / (mx - mn) : 0.5;
                seq_color(pn->fig->pal, t, col, sizeof col);
            }
            buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\" stroke=\"#FFFFFF\"/>\n",
                    r.x0 + j * cw, r.y0 + i * ch, cw, ch, col);
            if (it->mode != 1) {
                char num[32]; fmt_num(num, sizeof num, v);
                text_el(b, r.x0 + (j + 0.5) * cw, r.y0 + (i + 0.5) * ch + 4,
                        "middle", 10, 0, t > 0.62 ? "#FFFFFF" : "#1A1A1A", num);
            }
        }
    }
    if (it->labels2)
        for (int j = 0; j < it->m; j++)
            text_el(b, r.x0 + (j + 0.5) * cw, r.y1 + 16, "middle", 11, 0,
                    "#333333", it->labels2[j]);
    if (it->mode == 1) {
        /* colour bar: red (+lim) top, white (0), blue/teal (-lim) */
        double bx = r.x1 + 14, bw = 12;
        char cpos[16], cmid[16], cneg[16];
        diverging_color(1, cpos, sizeof cpos);
        diverging_color(0, cmid, sizeof cmid);
        diverging_color(-1, cneg, sizeof cneg);
        buf_fmt(b, "<defs><linearGradient id=\"divbar%d\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">"
                   "<stop offset=\"0\" stop-color=\"%s\"/>"
                   "<stop offset=\"0.5\" stop-color=\"%s\"/>"
                   "<stop offset=\"1\" stop-color=\"%s\"/>"
                   "</linearGradient></defs>\n", pn->index, cpos, cmid, cneg);
        buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"url(#divbar%d)\" stroke=\"#CCCCCC\"/>\n",
                bx, r.y0, bw, r.y1 - r.y0, pn->index);
        char num[32];
        fmt_num(num, sizeof num, lim);
        text_el(b, bx + bw + 5, r.y0 + 10, "start", 11, 0, "#333333", num);
        text_el(b, bx + bw + 5, (r.y0 + r.y1) / 2 + 4, "start", 11, 0,
                "#333333", "0");
        fmt_num(num, sizeof num, -lim);
        text_el(b, bx + bw + 5, r.y1, "start", 11, 0, "#333333", num);
    }
}

static void render_panel(Buf *b, PlotPanel *pn, double cx, double cy,
                         double cw, double ch) {
    Plot *fig = pn->fig;
    int has_heat = 0, has_div = 0;
    for (int j = 0; j < pn->nitems; j++) {
        if (pn->items[j].type == IT_HEATMAP) has_heat = 1;
        if (pn->items[j].type == IT_DIVERGING) has_div = 1;
    }
    int header = pn->header >= 0 ? pn->header : fig->panel_header;
    double ml = has_heat || has_div ? 72 : 58;
    double mr = pn->legend ? 24 : 78;      /* room for direct labels */
    double mt = header ? 46 : 34, mb = 44;
    Rect r = {cx + ml, cy + mt, cx + cw - mr, cy + ch - mb};
    if (r.x1 - r.x0 < 40) r.x1 = r.x0 + 40;
    if (r.y1 - r.y0 < 40) r.y1 = r.y0 + 40;

    /* panel letter + title */
    if (header) {
        /* journal style: pale header bar, circular letter badge */
        const char *accent = fig->cat_pal != PLOT_CAT_NONE
            ? plot_categorical_color(fig->cat_pal, 0)
            : plot_palette_color(fig->pal, 1);
        char bar[16], badge[16];
        tint_color(accent, 0.88, bar, sizeof bar);
        tint_color(accent, 0.55, badge, sizeof badge);
        buf_fmt(b, "<rect class=\"panel-header\" x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"30\" rx=\"6\" fill=\"%s\"/>\n",
                cx + 4, cy + 4, cw - 8, bar);
        buf_fmt(b, "<circle class=\"panel-badge\" cx=\"%.1f\" cy=\"%.1f\" r=\"10\" fill=\"%s\"/>\n",
                cx + 22, cy + 19, badge);
        char letter[2] = {(char)('A' + (pn->index % 26)), 0};
        text_el(b, cx + 22, cy + 24, "middle", 13, 1, "#1A1A1A", letter);
        if (pn->title)
            text_el(b, cx + 40, cy + 24, "start", 14, 1, "#1A1A1A",
                    pn->title);
    } else {
        char head[512];
        if (fig->npanels > 1)
            snprintf(head, sizeof head, "%c \xC2\xB7 %s", 'a' + pn->index,
                     pn->title ? pn->title : "");
        else
            snprintf(head, sizeof head, "%s", pn->title ? pn->title : "");
        if (head[0])
            text_el(b, cx + 8, cy + 20, "start", 14, 1, "#1A1A1A", head);
    }

    if (has_heat) {
        for (int j = 0; j < pn->nitems; j++)
            if (pn->items[j].type == IT_HEATMAP)
                render_heatmap(b, pn, &pn->items[j], r);
        return;
    }

    double xlo, xhi, ylo, yhi;
    panel_limits(pn, &xlo, &xhi, &ylo, &yhi);
#define MX(v) plot_map((v), xlo, xhi, r.x0, r.x1, pn->xlog)
#define MY(v) plot_map((v), ylo, yhi, r.y1, r.y0, pn->ylog)

    /* gridlines + ticks (minimal axes: left + bottom only) */
    double ticks[32]; int nt;
    char num[32];
    if (has_div) {
        nt = plot_nice_ticks(xlo, xhi, 6, ticks, 32);
        for (int i = 0; i < nt; i++) {
            double x = MX(ticks[i]);
            buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#E3E3E3\" stroke-width=\"1\"/>\n", x, r.y0, x, r.y1);
            fmt_num(num, sizeof num, ticks[i]);
            text_el(b, x, r.y1 + 16, "middle", 11, 0, "#555555", num);
        }
    } else {
        if (pn->ylog) {
            nt = 0;
            for (double e = ceil(log10(ylo)); e <= log10(yhi) && nt < 32; e++)
                ticks[nt++] = pow(10, e);
        } else nt = plot_nice_ticks(ylo, yhi, 6, ticks, 32);
        for (int i = 0; i < nt; i++) {
            double y = MY(ticks[i]);
            buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#E3E3E3\" stroke-width=\"1\"/>\n", r.x0, y, r.x1, y);
            fmt_num(num, sizeof num, ticks[i]);
            text_el(b, r.x0 - 6, y + 4, "end", 11, 0, "#555555", num);
        }
        /* x ticks unless categorical */
        int categorical = 0;
        for (int j = 0; j < pn->nitems; j++) {
            int t = pn->items[j].type;
            if (t == IT_BAR || t == IT_GROUPED || t == IT_BOX) categorical = 1;
        }
        if (!categorical) {
            if (pn->xlog) {
                nt = 0;
                for (double e = ceil(log10(xlo)); e <= log10(xhi) && nt < 32; e++)
                    ticks[nt++] = pow(10, e);
            } else nt = plot_nice_ticks(xlo, xhi, 7, ticks, 32);
            for (int i = 0; i < nt; i++) {
                fmt_num(num, sizeof num, ticks[i]);
                text_el(b, MX(ticks[i]), r.y1 + 16, "middle", 11, 0,
                        "#555555", num);
            }
        }
    }
    buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#999999\"/>\n", r.x0, r.y0, r.x0, r.y1);
    buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#999999\"/>\n", r.x0, r.y1, r.x1, r.y1);
    if (pn->xlabel)
        text_el(b, (r.x0 + r.x1) / 2, cy + ch - 8, "middle", 12, 0,
                "#333333", pn->xlabel);
    if (pn->ylabel) {
        buf_fmt(b, "<text x=\"%.1f\" y=\"%.1f\" text-anchor=\"middle\" font-size=\"12\" fill=\"#333333\" transform=\"rotate(-90 %.1f %.1f)\">",
                cx + 16, (r.y0 + r.y1) / 2, cx + 16, (r.y0 + r.y1) / 2);
        buf_esc(b, pn->ylabel);
        buf_put(b, "</text>\n");
    }

    int series_idx = 0;
    for (int j = 0; j < pn->nitems; j++) {
        Item *it = &pn->items[j];
        const char *col = series_color(fig, it->color, it->color_explicit);
        switch (it->type) {
        case IT_BAND: {
            buf_put(b, "<path d=\"");
            for (int i = 0; i < it->n; i++)
                buf_fmt(b, "%s%.1f,%.1f", i ? "L" : "M", MX(it->x[i]), MY(it->z[i]));
            for (int i = it->n - 1; i >= 0; i--)
                buf_fmt(b, "L%.1f,%.1f", MX(it->x[i]), MY(it->y[i]));
            buf_fmt(b, "Z\" fill=\"%s\" fill-opacity=\"0.55\" stroke=\"none\"/>\n", col);
        } break;
        case IT_LINE: {
            buf_put(b, "<path d=\"");
            for (int i = 0; i < it->n; i++)
                buf_fmt(b, "%s%.1f,%.1f", i ? "L" : "M", MX(it->x[i]), MY(it->y[i]));
            buf_fmt(b, "\" fill=\"none\" stroke=\"%s\" stroke-width=\"%.1f\"%s/>\n",
                    col, WIDTHS[series_idx % 4], DASHES[series_idx % 4]);
            if (it->label && !pn->legend && it->n > 0)
                text_el(b, MX(it->x[it->n - 1]) + 6, MY(it->y[it->n - 1]) + 4,
                        "start", 12, 1, col, it->label);
            series_idx++;
        } break;
        case IT_SCATTER: {
            for (int i = 0; i < it->n; i++)
                buf_fmt(b, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3.2\" fill=\"%s\" fill-opacity=\"0.75\"/>\n",
                        MX(it->x[i]), MY(it->y[i]), col);
            if (it->label && !pn->legend && it->n > 0)
                text_el(b, MX(it->x[it->n - 1]) + 6, MY(it->y[it->n - 1]) + 4,
                        "start", 12, 1, col, it->label);
            series_idx++;
        } break;
        case IT_ERRORBAR: {
            for (int i = 0; i < it->n; i++) {
                double x = MX(it->x[i]);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\" stroke-width=\"1.4\"/>\n",
                        x, MY(it->y[i] - it->z[i]), x, MY(it->y[i] + it->z[i]), col);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\" stroke-width=\"1.4\"/>\n",
                        x - 4, MY(it->y[i] + it->z[i]), x + 4, MY(it->y[i] + it->z[i]), col);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\" stroke-width=\"1.4\"/>\n",
                        x - 4, MY(it->y[i] - it->z[i]), x + 4, MY(it->y[i] - it->z[i]), col);
                buf_fmt(b, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"3\" fill=\"%s\"/>\n",
                        x, MY(it->y[i]), col);
            }
            if (it->label && !pn->legend && it->n > 0)
                text_el(b, MX(it->x[it->n - 1]) + 6, MY(it->y[it->n - 1]) + 4,
                        "start", 12, 1, col, it->label);
            series_idx++;
        } break;
        case IT_BAR: {
            double bw = (MX(0.5) - MX(-0.5)) * 0.62;
            for (int i = 0; i < it->n; i++) {
                double x = MX(i), y = MY(it->y[i]), y0 = MY(0);
                buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\"/>\n",
                        x - bw / 2, fmin(y, y0), bw, fabs(y0 - y),
                        fig->cat_pal != PLOT_CAT_NONE
                            ? plot_categorical_color(fig->cat_pal, i) : col);
                fmt_num(num, sizeof num, it->y[i]);
                text_el(b, x, (it->y[i] >= 0 ? y - 5 : y + 14), "middle",
                        11, 0, "#333333", num);
                if (it->labels)
                    text_el(b, x, r.y1 + 16, "middle", 11, 0, "#333333",
                            it->labels[i]);
            }
        } break;
        case IT_GROUPED: {
            double slot = (MX(0.5) - MX(-0.5)) * 0.78;
            double bw = slot / it->m;
            for (int i = 0; i < it->n; i++) {
                for (int s = 0; s < it->m; s++) {
                    double v = it->y[s * it->n + i];
                    double x = MX(i) - slot / 2 + s * bw;
                    double y = MY(v), y0 = MY(0);
                    buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\"/>\n",
                            x, fmin(y, y0), bw * 0.92, fabs(y0 - y),
                            fig->cat_pal != PLOT_CAT_NONE
                                ? plot_categorical_color(fig->cat_pal, s)
                                : plot_palette_color(fig->pal, s % 5));
                }
                if (it->labels)
                    text_el(b, MX(i), r.y1 + 16, "middle", 11, 0, "#333333",
                            it->labels[i]);
            }
            /* direct series labels above last group */
            if (!pn->legend && it->labels2)
                for (int s = 0; s < it->m; s++) {
                    double v = it->y[s * it->n + it->n - 1];
                    text_el(b, MX(it->n - 1) + slot / 2 + 6, MY(v) + 4,
                            "start", 12, 1,
                            fig->cat_pal != PLOT_CAT_NONE
                                ? plot_categorical_color(fig->cat_pal, s)
                                : plot_palette_color(fig->pal, s % 5),
                            it->labels2[s]);
                }
        } break;
        case IT_DIVERGING: {
            double bh = (r.y1 - r.y0) / it->n * 0.6;
            double x0 = MX(0);
            buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"#666666\"/>\n",
                    x0, r.y0, x0, r.y1);
            for (int i = 0; i < it->n; i++) {
                double y = MY(it->n - 1 - i); /* first label on top */
                double x = MX(it->y[i]);
                const char *c = plot_palette_color(fig->pal,
                                                   it->y[i] >= 0 ? 0 : 2);
                buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\"/>\n",
                        fmin(x, x0), y - bh / 2, fabs(x - x0), bh, c);
                fmt_num(num, sizeof num, it->y[i]);
                text_el(b, it->y[i] >= 0 ? x + 5 : x - 5, y + 4,
                        it->y[i] >= 0 ? "start" : "end", 11, 0, "#333333", num);
                if (it->labels)
                    text_el(b, r.x0 - 6, y + 4, "end", 11, 0, "#333333",
                            it->labels[i]);
            }
        } break;
        case IT_HIST: {
            double mn = 1e300, mx = -1e300;
            for (int i = 0; i < it->n; i++) { mn = fmin(mn, it->x[i]); mx = fmax(mx, it->x[i]); }
            double bw = (mx - mn) / it->bins; if (bw <= 0) bw = 1;
            int *cnt = calloc(it->bins, sizeof(int));
            for (int i = 0; i < it->n; i++) {
                int bb = (int)((it->x[i] - mn) / bw);
                if (bb >= it->bins) bb = it->bins - 1;
                if (bb < 0) bb = 0;
                cnt[bb]++;
            }
            for (int i = 0; i < it->bins; i++) {
                double xa = MX(mn + i * bw), xb = MX(mn + (i + 1) * bw);
                double y = MY(cnt[i]), y0 = MY(0);
                buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\" stroke=\"#FFFFFF\"/>\n",
                        xa, y, fmax(xb - xa - 1, 1), y0 - y, col);
            }
            free(cnt);
        } break;
        case IT_BOX: {
            double bw = (MX(0.5) - MX(-0.5)) * 0.5;
            int off = 0;
            for (int g = 0; g < it->n; g++) {
                int cnt = it->counts[g];
                double *s = xcopy(it->x + off, cnt);
                qsort(s, cnt, sizeof(double), cmp_d);
                double q1 = quantile(s, cnt, 0.25), med = quantile(s, cnt, 0.5);
                double q3 = quantile(s, cnt, 0.75), iqr = q3 - q1;
                double lo = s[0], hi = s[cnt - 1];
                for (int i = 0; i < cnt; i++)
                    if (s[i] >= q1 - 1.5 * iqr) { lo = s[i]; break; }
                for (int i = cnt - 1; i >= 0; i--)
                    if (s[i] <= q3 + 1.5 * iqr) { hi = s[i]; break; }
                double x = MX(g);
                const char *gcol = fig->cat_pal != PLOT_CAT_NONE
                    ? plot_categorical_color(fig->cat_pal, g) : col;
                buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" fill=\"%s\" fill-opacity=\"%s\" stroke=\"%s\" stroke-width=\"1.4\"/>\n",
                        x - bw / 2, MY(q3), bw, MY(q1) - MY(q3), gcol,
                        fig->cat_pal != PLOT_CAT_NONE ? "0.85" : "0.35", gcol);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\" stroke-width=\"2\"/>\n",
                        x - bw / 2, MY(med), x + bw / 2, MY(med), "#1A1A1A");
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\"/>\n",
                        x, MY(hi), x, MY(lo), gcol);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\"/>\n",
                        x - bw / 4, MY(hi), x + bw / 4, MY(hi), gcol);
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\"/>\n",
                        x - bw / 4, MY(lo), x + bw / 4, MY(lo), gcol);
                for (int i = 0; i < cnt; i++)
                    if (s[i] < lo || s[i] > hi)
                        buf_fmt(b, "<circle cx=\"%.1f\" cy=\"%.1f\" r=\"2.5\" fill=\"%s\"/>\n",
                                x, MY(s[i]), gcol);
                if (it->labels)
                    text_el(b, x, r.y1 + 16, "middle", 11, 0, "#333333",
                            it->labels[g]);
                free(s);
                off += cnt;
            }
        } break;
        case IT_DENSITY: {
            double h = plot_kde_bandwidth(it->x, it->n);
            double mn = 1e300, mx = -1e300;
            for (int i = 0; i < it->n; i++) {
                mn = fmin(mn, it->x[i]); mx = fmax(mx, it->x[i]);
            }
            double xa = mn - 3 * h, xb = mx + 3 * h;
            enum { GRID = 160 };
            double peak_x = xa, peak_y = 0;
            buf_put(b, "<path class=\"density\" d=\"");
            buf_fmt(b, "M%.1f,%.1f", MX(xa), MY(0));
            for (int i = 0; i <= GRID; i++) {
                double xv = xa + (xb - xa) * i / GRID;
                double yv = plot_kde_eval(it->x, it->n, h, xv);
                if (yv > peak_y) { peak_y = yv; peak_x = xv; }
                buf_fmt(b, "L%.1f,%.1f", MX(xv), MY(yv));
            }
            buf_fmt(b, "L%.1f,%.1fZ\" fill=\"%s\" fill-opacity=\"0.28\" stroke=\"%s\" stroke-width=\"2\"/>\n",
                    MX(xb), MY(0), col, col);
            if (it->label && !pn->legend)
                text_el(b, MX(peak_x), MY(peak_y) - 6, "middle", 12, 1,
                        col, it->label);
            series_idx++;
        } break;
        default: break;
        }
    }

    if (pn->legend) {
        double lx = r.x0 + 10, ly = r.y0 + 10;
        int row = 0;
        for (int j = 0; j < pn->nitems; j++) {
            Item *it = &pn->items[j];
            if (it->type == IT_GROUPED && it->labels2) {
                for (int s = 0; s < it->m; s++, row++) {
                    buf_fmt(b, "<rect x=\"%.1f\" y=\"%.1f\" width=\"14\" height=\"10\" fill=\"%s\"/>\n",
                            lx, ly + row * 18,
                            fig->cat_pal != PLOT_CAT_NONE
                                ? plot_categorical_color(fig->cat_pal, s)
                                : plot_palette_color(fig->pal, s % 5));
                    text_el(b, lx + 20, ly + row * 18 + 10, "start", 11, 0,
                            "#333333", it->labels2[s]);
                }
            } else if (it->label) {
                buf_fmt(b, "<line x1=\"%.1f\" y1=\"%.1f\" x2=\"%.1f\" y2=\"%.1f\" stroke=\"%s\" stroke-width=\"2.2\"/>\n",
                        lx, ly + row * 18 + 5, lx + 14, ly + row * 18 + 5,
                        series_color(fig, it->color, it->color_explicit));
                text_el(b, lx + 20, ly + row * 18 + 10, "start", 11, 0,
                        "#333333", it->label);
                row++;
            }
        }
    }
#undef MX
#undef MY
}

char *plot_render(Plot *p) {
    Buf b = {0};
    buf_fmt(&b, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%d\" height=\"%d\" viewBox=\"0 0 %d %d\" font-family=\"Helvetica, Arial, sans-serif\">\n",
            p->w, p->h, p->w, p->h);
    buf_fmt(&b, "<rect x=\"0\" y=\"0\" width=\"%d\" height=\"%d\" fill=\"#FFFFFF\"/>\n",
            p->w, p->h);
    double top = 0;
    if (p->title) {
        text_el(&b, p->w / 2.0, 26, "middle", 17, 1, "#1A1A1A", p->title);
        top = 38;
    }
    for (int i = 0; i < p->npanels; i++) {
        PlotPanel *pn = p->panels[i];
        double cw = (double)p->w / pn->cols;
        double ch = (p->h - top) / pn->rows;
        render_panel(&b, pn, pn->col * cw, top + pn->row * ch, cw, ch);
    }
    buf_put(&b, "</svg>\n");
    return b.s;
}
int plot_save(Plot *p, const char *path) {
    char *svg = plot_render(p);
    FILE *f = fopen(path, "w");
    if (!f) { free(svg); return -1; }
    fputs(svg, f);
    fclose(f);
    free(svg);
    return 0;
}
