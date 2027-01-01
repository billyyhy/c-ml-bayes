#include "plot.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0;
#define CHECK(name, cond) do { \
    printf("%-44s %s\n", name, (cond) ? "PASS" : "FAIL"); \
    if (!(cond)) fails++; } while (0)
static int count_sub(const char *s, const char *sub) {
    int n = 0; size_t l = strlen(sub);
    while ((s = strstr(s, sub))) { n++; s += l; }
    return n;
}
int main(void) {
    /* tick algorithm */
    double t[32];
    int n = plot_nice_ticks(0, 97, 6, t, 32);
    CHECK("ticks 0..97 step 20", n == 5 && t[0] == 0 && t[4] == 80);
    n = plot_nice_ticks(0.13, 0.87, 6, t, 32);
    CHECK("ticks fractional", n >= 4 && fabs(t[1] - t[0] - 0.1) < 1e-12);
    n = plot_nice_ticks(-3.2, 4.8, 6, t, 32);
    CHECK("ticks crossing zero", t[0] == -3 && t[n-1] == 4);
    n = plot_nice_ticks(5, 5, 6, t, 32);
    CHECK("ticks degenerate", n == 1 && t[0] == 5);

    /* coordinate mapping */
    CHECK("map linear midpoint", fabs(plot_map(5,0,10,0,100,0)-50) < 1e-12);
    CHECK("map linear ends", plot_map(0,0,10,20,120,0)==20 &&
          plot_map(10,0,10,20,120,0)==120);
    CHECK("map log decade", fabs(plot_map(100,1,10000,0,400,1)-200) < 1e-9);
    CHECK("map log clamp nonpositive", plot_map(-5,1,100,0,200,1)==0);

    /* palette */
    CHECK("palette blues dark", strcmp(plot_palette_color(0,0),"#08306B")==0);
    CHECK("palette clamp", strcmp(plot_palette_color(0,99),"#F7FBFF")==0);

    /* full figure: 2 panels, line+band+scatter, escaping */
    Plot *p = plot_create(900, 420, "Test <&> figure");
    PlotPanel *a = plot_add_panel(p, 0, 0, 1, 2, "Growth");
    double x[50], y[50], lo[50], hi[50], ys[50];
    for (int i = 0; i < 50; i++) {
        x[i] = i; y[i] = 100 * exp(0.02 * i);
        lo[i] = y[i] * 0.92; hi[i] = y[i] * 1.08; ys[i] = y[i] * 0.8;
    }
    plot_ci_band(a, x, lo, hi, 50, 3);
    plot_line(a, x, y, 50, "strategy", 0);
    plot_line(a, x, ys, 50, "benchmark", 1);
    plot_set_xlabel(a, "days"); plot_set_ylabel(a, "equity");
    PlotPanel *b = plot_add_panel(p, 0, 1, 1, 2, "Sectors");
    const char *labs[] = {"XLK","XLE","XLU","XLP"};
    double vals[] = {2.4, 1.1, -0.8, -1.6};
    plot_diverging_bar(b, labs, vals, 4);
    char *svg = plot_render(p);
    CHECK("svg root", strstr(svg, "<svg ") != NULL);
    CHECK("svg closes", strstr(svg, "</svg>") != NULL);
    CHECK("title escaped", strstr(svg, "Test &lt;&amp;&gt; figure") != NULL);
    CHECK("panel letters", strstr(svg, "a \xC2\xB7 Growth") != NULL &&
          strstr(svg, "b \xC2\xB7 Sectors") != NULL);
    CHECK("direct labels", strstr(svg, ">strategy<") != NULL &&
          strstr(svg, ">benchmark<") != NULL);
    CHECK("palette colours used", strstr(svg, "#08306B") != NULL &&
          strstr(svg, "#2171B5") != NULL);
    CHECK("diverging rects", count_sub(svg, "<rect") >= 5);
    CHECK("white background", strstr(svg, "fill=\"#FFFFFF\"") != NULL);
    free(svg); plot_free(p);

    /* log axis + errorbar + scatter */
    p = plot_create(700, 450, NULL);
    a = plot_add_panel(p, 0, 0, 1, 1, "Log scale");
    double lx[] = {1,10,100,1000}, ly[] = {2,20,200,2000}, le[] = {0.3,3,30,300};
    plot_errorbar(a, lx, ly, le, 4, "obs", 0);
    plot_scatter(a, lx, ly, 4, NULL, 1);
    plot_set_xlog(a, 1); plot_set_ylog(a, 1);
    svg = plot_render(p);
    CHECK("log ticks present", strstr(svg, ">1000<") != NULL &&
          strstr(svg, ">100<") != NULL);
    CHECK("errorbar circles", count_sub(svg, "<circle") == 8);
    free(svg); plot_free(p);

    /* bar, grouped, histogram, box, heatmap */
    p = plot_create(1000, 700, "Types");
    a = plot_add_panel(p, 0, 0, 2, 2, "Grouped");
    const char *cats[] = {"Q1","Q2","Q3"};
    const char *sers[] = {"A","B"};
    double gv[] = {3,5,4, 2,4,6};
    plot_grouped_bar(a, cats, 3, sers, gv, 2);
    b = plot_add_panel(p, 0, 1, 2, 2, "Hist");
    double data[400];
    unsigned s = 12345;
    for (int i = 0; i < 400; i++) {
        s = s * 1103515245 + 12345;
        double u1 = ((s >> 8) & 0xFFFF) / 65536.0 + 1e-9;
        s = s * 1103515245 + 12345;
        double u2 = ((s >> 8) & 0xFFFF) / 65536.0;
        data[i] = sqrt(-2 * log(u1)) * cos(6.283185307 * u2);
    }
    plot_histogram(b, data, 400, 16, 1);
    PlotPanel *c = plot_add_panel(p, 1, 0, 2, 2, "Box");
    const char *bl[] = {"g1","g2"};
    double bd[20]; int bc[] = {10, 10};
    for (int i = 0; i < 10; i++) { bd[i] = i; bd[10+i] = 5 + i * 0.5; }
    bd[9] = 100; /* outlier */
    plot_box(c, bl, bd, bc, 2);
    PlotPanel *d = plot_add_panel(p, 1, 1, 2, 2, "Corr");
    double mat[] = {1,0.8,0.2, 0.8,1,0.5, 0.2,0.5,1};
    const char *rl[] = {"XLK","XLF","XLE"};
    plot_heatmap(d, mat, 3, 3, rl, rl);
    svg = plot_render(p);
    CHECK("grouped labels", strstr(svg, ">Q1<") != NULL && strstr(svg, ">A<") != NULL);
    CHECK("heatmap cells", count_sub(svg, "stroke=\"#FFFFFF\"") >= 9 + 16);
    CHECK("heatmap value text", strstr(svg, ">0.8<") != NULL);
    CHECK("box outlier dot", count_sub(svg, "<circle") >= 1);
    CHECK("four panels lettered", strstr(svg, "d \xC2\xB7 Corr") != NULL);
    CHECK("save file", plot_save(p, "/tmp/libplot_test.svg") == 0);
    free(svg); plot_free(p);

    /* legend mode */
    p = plot_create(600, 400, NULL);
    a = plot_add_panel(p, 0, 0, 1, 1, NULL);
    double xx[] = {0,1,2}, yy[] = {0,1,0};
    plot_line(a, xx, yy, 3, "series one", 0);
    plot_set_legend(a, 1);
    svg = plot_render(p);
    CHECK("legend label", strstr(svg, ">series one<") != NULL);
    free(svg); plot_free(p);

    printf(fails ? "FAILURES: %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
