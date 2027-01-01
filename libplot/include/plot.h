/* libplot — dependency-free C plotting to SVG.
 *
 * Scientific figure style: white background, bold title, panel
 * letters (a ·, b ·, ...), direct labels, minimal axes, thin
 * gridlines, 5-step sequential palettes readable in black-and-white
 * (dark = large/emphasis, light = small/background).
 */
#ifndef PLOT_H
#define PLOT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Plot Plot;
typedef struct PlotPanel PlotPanel;

typedef enum {
    PLOT_PALETTE_BLUES = 0,          /* default */
    PLOT_PALETTE_INDIGO_ROSE,
    PLOT_PALETTE_TEAL_GOLD,
    PLOT_PALETTE_PURPLE_PINK_GREEN
} PlotPalette;

/* Figure lifecycle. title may be NULL. */
Plot *plot_create(int width, int height, const char *title);
void plot_free(Plot *p);
void plot_set_palette(Plot *p, PlotPalette pal);
/* Palette step 0..4 (0 = darkest). Returns "#RRGGBB". */
const char *plot_palette_color(PlotPalette pal, int step);

/* Add a panel in a rows x cols grid at (row, col), 0-based.
 * Panels are lettered automatically in creation order: a ·, b ·, ...
 * Pass title NULL for no panel title (letter still shown if >1 panel). */
PlotPanel *plot_add_panel(Plot *p, int row, int col, int rows, int cols,
                          const char *title);

void plot_set_xlabel(PlotPanel *pn, const char *label);
void plot_set_ylabel(PlotPanel *pn, const char *label);
void plot_set_xlim(PlotPanel *pn, double lo, double hi);
void plot_set_ylim(PlotPanel *pn, double lo, double hi);
void plot_set_xlog(PlotPanel *pn, int on);   /* log10 axis; data must be > 0 */
void plot_set_ylog(PlotPanel *pn, int on);
void plot_set_legend(PlotPanel *pn, int on); /* default: direct labels */

/* Series. label may be NULL. color_step 0..4 picks palette step;
 * pass -1 to auto-cycle. Data is copied. */
void plot_line(PlotPanel *pn, const double *x, const double *y, int n,
               const char *label, int color_step);
void plot_scatter(PlotPanel *pn, const double *x, const double *y, int n,
                  const char *label, int color_step);
/* Vertical error bars: y +/- err. */
void plot_errorbar(PlotPanel *pn, const double *x, const double *y,
                   const double *err, int n, const char *label,
                   int color_step);
/* Filled confidence band between lo and hi over x. */
void plot_ci_band(PlotPanel *pn, const double *x, const double *lo,
                  const double *hi, int n, int color_step);

/* Categorical charts. labels: n strings. */
void plot_bar(PlotPanel *pn, const char *const *labels,
              const double *values, int n, int color_step);
/* Grouped bars: values is n_series x n_cat row-major. */
void plot_grouped_bar(PlotPanel *pn, const char *const *cat_labels, int n_cat,
                      const char *const *series_labels,
                      const double *values, int n_series);
/* Horizontal diverging bars, sorted as given; positive dark, negative
 * mid-step, value labels at bar ends. */
void plot_diverging_bar(PlotPanel *pn, const char *const *labels,
                        const double *values, int n);
/* Histogram of data into bins equal-width bins. */
void plot_histogram(PlotPanel *pn, const double *data, int n, int bins,
                    int color_step);
/* Heatmap: matrix rows x cols row-major; row/col labels may be NULL.
 * Sequential palette: dark = large. Cell values printed. */
void plot_heatmap(PlotPanel *pn, const double *matrix, int rows, int cols,
                  const char *const *row_labels,
                  const char *const *col_labels);
/* Box plots: groups[i] has counts[i] values in flat data (concatenated).
 * Quartiles by linear interpolation; whiskers 1.5 IQR; outliers dots. */
void plot_box(PlotPanel *pn, const char *const *labels,
              const double *data, const int *counts, int n_groups);

/* Render. plot_save writes file, returns 0 on success.
 * plot_render returns malloc'd SVG string (caller frees). */
int plot_save(Plot *p, const char *path);
char *plot_render(Plot *p);

/* Helpers exposed for testing/reuse. */
/* Nice-number ticks covering [lo, hi], about `target` ticks.
 * Writes up to max_out ticks, returns count. */
int plot_nice_ticks(double lo, double hi, int target,
                    double *out, int max_out);
/* Map value in [lo,hi] to [a,b]; log10 scale if log_scale. */
double plot_map(double v, double lo, double hi, double a, double b,
                int log_scale);

#ifdef __cplusplus
}
#endif
#endif
