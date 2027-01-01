# libplot

Dependency-free C plotting to **SVG** — vector output that embeds
directly in GitHub READMEs, scales without rasterising, and needs
nothing beyond `libm`.

Style follows a fixed scientific-figure convention: white
background, bold titles, panel letters (`a ·`, `b ·`, …), direct
labels instead of legends (legend optional), minimal axes (left +
bottom), thin gridlines, and 5-step sequential palettes that stay
readable in black-and-white (dark = large/emphasis; series also
differ by line width and dash pattern).

## Palettes

| Palette | Steps (dark → light) | Use |
|---|---|---|
| Blues (default) | `#08306B #2171B5 #6BAED6 #C6DBEF #F7FBFF` | finance / engineering |
| Indigo–rose | `#1A1A40 #4E4C8C #A77CA6 #E7B6B6 #FBEDEA` | distributions, trajectories |
| Teal–gold | `#0F2A3D #23626E #4F9E96 #E9BE55 #F5F1E3` | grouped comparisons |
| Purple–pink–green | `#3B0F3F #7A2E6B #C0567A #B5CF6B #F4F7D9` | composition, diverging |

### Categorical journal palettes

For unordered groups (series, box groups, grouped-bar series,
density groups), eight 5-colour categorical palettes from the
public ggsci journal palette values are built in:
`PLOT_CAT_NPG`, `PLOT_CAT_BMJ`, `PLOT_CAT_JAMA`,
`PLOT_CAT_FRONTIERS`, `PLOT_CAT_LANCET_ONCOLOGY`, `PLOT_CAT_NEJM`,
`PLOT_CAT_SCIENCE_AAAS`, `PLOT_CAT_JCO`
(e.g. NPG `#E64B35 #4DBBD5 #00A087 #3C5488 #F39B7F`).

Division of labour: **categorical** hues distinguish groups and
carry no ordering; **sequential** ramps above encode continuous
magnitude (heatmaps, ranked values) and stay greyscale-readable.
Do not encode magnitude with categorical hues. Series colour
indices cycle modulo 5.

```c
plot_set_categorical_palette(p, PLOT_CAT_NPG);
plot_set_panel_header(p, 1);   /* journal panel headers */
```

Panel headers (optional, default off): pale header bar, circular
letter badge (A, B, …) and bold title, journal-figure style.
Default remains the minimal `a · title` lettering.

## Quickstart

```c
#include "plot.h"
Plot *p = plot_create(900, 440, "Equity curve");
PlotPanel *a = plot_add_panel(p, 0, 0, 1, 1, NULL);
plot_ci_band(a, x, lo, hi, n, 3);
plot_line(a, x, strat, n, "strategy", 0);   /* direct label */
plot_line(a, x, bench, n, "SPY", 1);
plot_set_xlabel(a, "trading days");
plot_set_ylabel(a, "growth of 100");
plot_save(p, "equity.svg");
plot_free(p);
```

```sh
make test        # unit tests + regenerates examples/*.svg
```

## Chart types

Line (multi-series), scatter, grouped bar, diverging bar,
histogram, density (Gaussian KDE, Silverman bandwidth, translucent
overlapping groups), heatmap (sequential with cell values, or
diverging blue/teal–white–red with colour bar for signed values),
error bars, CI bands, box plots (1.5 IQR whiskers, outlier dots).
Multi-panel grids with automatic lettering; linear and log10 axes;
nice-number tick selection; autoscaling with manual override.

Examples (`examples/examples.c`, illustrative data):
`equity_curve.svg`, `sector_diverging.svg`,
`correlation_heatmap.svg`, and `journal_panels.svg`
(NPG palette + panel headers, six panels:
box/scatter/grouped bar/line/diverging heatmap/density).

## Limits (honest)

- **No interactivity** — static SVG only. For hover/zoom, render
  the same data in a browser library instead.
- **No PNG output.** Convert with e.g. `rsvg-convert -w 1600 in.svg
  -o out.png`, Inkscape, or a headless browser. SVG is the native
  format because it embeds in GitHub and stays sharp in print.
- **Fonts are system fonts** (Helvetica/Arial fallback chain);
  text metrics are approximated, so very long direct labels can
  overflow the right margin — shorten labels or widen the figure.
- No date axis (plot day index and label manually), no twin axes,
  no contour/3D, heatmap is the only matrix view.
- Box plot is the simplified Tukey form; no notches/violin.

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libplot.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. No OpenMP. The shared library is opt-in (`make libplot.dll` / `.so` / `.dylib`); `all` still builds only the static library, tests and examples, as before.
