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

    /* categorical journal palettes */
    CHECK("cat NPG first", strcmp(plot_categorical_color(PLOT_CAT_NPG,0),"#E64B35")==0);
    CHECK("cat JCO last", strcmp(plot_categorical_color(PLOT_CAT_JCO,4),"#7AA6DC")==0);
    CHECK("cat cycle mod5", strcmp(plot_categorical_color(PLOT_CAT_NEJM,7),
          plot_categorical_color(PLOT_CAT_NEJM,2))==0);
    CHECK("cat negative wrap", strcmp(plot_categorical_color(PLOT_CAT_BMJ,-1),
          plot_categorical_color(PLOT_CAT_BMJ,4))==0);
    CHECK("cat none NULL", plot_categorical_color(PLOT_CAT_NONE,0)==NULL);
    CHECK("cat names", strcmp(plot_categorical_palette_name(PLOT_CAT_SCIENCE_AAAS),
          "Science (AAAS)")==0);

    /* KDE helpers: bandwidth positive, density integrates to ~1,
       peak near centre of symmetric data */
    {
        double kd[200];
        unsigned ks = 999;
        for (int i = 0; i < 200; i++) {
            ks = ks * 1103515245 + 12345;
            double u1 = ((ks >> 8) & 0xFFFF) / 65536.0 + 1e-9;
            ks = ks * 1103515245 + 12345;
            double u2 = ((ks >> 8) & 0xFFFF) / 65536.0;
            kd[i] = 2 + sqrt(-2 * log(u1)) * cos(6.283185307 * u2);
        }
        double h = plot_kde_bandwidth(kd, 200);
        CHECK("kde bandwidth sane", h > 0.05 && h < 1.0);
        double integ = 0;
        for (double xv = -4; xv <= 8; xv += 0.01)
            integ += plot_kde_eval(kd, 200, h, xv) * 0.01;
        CHECK("kde integrates to 1", fabs(integ - 1) < 0.02);
        CHECK("kde peak near mean",
              plot_kde_eval(kd,200,h,2) > plot_kde_eval(kd,200,h,5));
        CHECK("kde degenerate", plot_kde_bandwidth(kd,1) == 1.0 &&
              plot_kde_eval(kd,0,h,0) == 0);
    }

    /* journal style figure: header, categorical, density, diverging */
    p = plot_create(1100, 760, "Journal style (illustrative)");
    plot_set_categorical_palette(p, PLOT_CAT_NPG);
    plot_set_panel_header(p, 1);
    a = plot_add_panel(p, 0, 0, 2, 2, "Box Plot");
    {
        const char *gl[] = {"G1","G2","G3","G4","G5"};
        double gd[250]; int gc[5];
        unsigned gs = 4242;
        for (int g = 0; g < 5; g++) {
            gc[g] = 50;
            for (int i = 0; i < 50; i++) {
                gs = gs * 1103515245 + 12345;
                double u1 = ((gs >> 8) & 0xFFFF) / 65536.0 + 1e-9;
                gs = gs * 1103515245 + 12345;
                double u2 = ((gs >> 8) & 0xFFFF) / 65536.0;
                gd[g*50+i] = 5 - 0.3*g +
                    sqrt(-2*log(u1)) * cos(6.283185307*u2) * 1.4;
            }
        }
        plot_box(a, gl, gd, gc, 5);
        plot_set_ylabel(a, "Measurement");
    }
    b = plot_add_panel(p, 0, 1, 2, 2, "Density Plot");
    {
        double dd[300];
        unsigned ds = 777;
        for (int g = 0; g < 3; g++) {
            for (int i = 0; i < 100; i++) {
                ds = ds * 1103515245 + 12345;
                double u1 = ((ds >> 8) & 0xFFFF) / 65536.0 + 1e-9;
                ds = ds * 1103515245 + 12345;
                double u2 = ((ds >> 8) & 0xFFFF) / 65536.0;
                dd[i] = -1.5 + 1.5*g +
                    sqrt(-2*log(u1)) * cos(6.283185307*u2);
            }
            char lab[8]; snprintf(lab, sizeof lab, "G%d", g+1);
            plot_density(b, dd, 100, lab, -1);
        }
        plot_set_xlabel(b, "Value"); plot_set_ylabel(b, "Density");
    }
    c = plot_add_panel(p, 1, 0, 2, 2, "Heatmap");
    {
        double hm[24];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 6; j++)
                hm[i*6+j] = 2.0 * cos((i - j) * 0.9);
        const char *hr[] = {"M1","M2","M3","M4"};
        const char *hc[] = {"C1","C2","C3","C4","C5","C6"};
        plot_heatmap_diverging(c, hm, 4, 6, hr, hc, 2.0);
    }
    d = plot_add_panel(p, 1, 1, 2, 2, "Grouped Bar Chart");
    {
        const char *cats2[] = {"A","B","C","D"};
        const char *sers2[] = {"S1","S2","S3","S4","S5"};
        double gv2[20];
        for (int s2 = 0; s2 < 5; s2++)
            for (int i = 0; i < 4; i++)
                gv2[s2*4+i] = 0.35 + 0.08 * ((s2 + i) % 5);
        plot_grouped_bar(d, cats2, 4, sers2, gv2, 5);
        plot_set_ylabel(d, "Response");
    }
    svg = plot_render(p);
    CHECK("panel headers", count_sub(svg, "panel-header") == 4);
    CHECK("panel badges", count_sub(svg, "panel-badge") == 4 &&
          strstr(svg, ">A<") != NULL && strstr(svg, ">D<") != NULL);
    CHECK("header titles", strstr(svg, ">Box Plot<") != NULL &&
          strstr(svg, ">Density Plot<") != NULL);
    CHECK("no minimal letters in header mode",
          strstr(svg, "a \xC2\xB7") == NULL);
    CHECK("NPG colours used", strstr(svg, "#E64B35") != NULL &&
          strstr(svg, "#4DBBD5") != NULL && strstr(svg, "#00A087") != NULL);
    CHECK("density paths", count_sub(svg, "class=\"density\"") == 3);
    CHECK("density translucent", strstr(svg, "fill-opacity=\"0.28\"") != NULL);
    CHECK("diverging colourbar", strstr(svg, "divbar") != NULL &&
          strstr(svg, "#D7301F") != NULL && strstr(svg, "#1F78B4") != NULL);
    CHECK("diverging limit labels", strstr(svg, ">2<") != NULL &&
          strstr(svg, ">-2<") != NULL);
    free(svg); plot_free(p);

    /* header off by default, panel override on */
    p = plot_create(600, 400, NULL);
    a = plot_add_panel(p, 0, 0, 1, 1, "Solo");
    plot_panel_set_header(a, 1);
    plot_line(a, xx, yy, 3, NULL, 0);
    svg = plot_render(p);
    CHECK("panel header override", count_sub(svg, "panel-badge") == 1);
    free(svg); plot_free(p);

    printf(fails ? "FAILURES: %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
