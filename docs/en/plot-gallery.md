# Plot Gallery

**English** | [简体中文](../zh/plot-gallery.md)

A compact recipe gallery for the `Plots` facade — the shortest working call
shapes for 2D charts on the SVG backend, plus the gotchas that make a call
shape compile-fail or silently change meaning. Every snippet here was compiled
and run against the SVG backend at library HEAD.

The SVG backend is the default and the only backend that ships with this
library. `Plots.of()` / `Plots.of(w, h)` declare `IPlot` (default-provider
runtime class `com.yishape.lab.math.plot.svg.SvgPlot`); `Plots.ofSvg()` returns
`SvgPlot`. Prefer `Plots.ofSvg(w, h)` — the concrete `SvgPlot` type unlocks a
few SVG-only tuning methods (see [Export and interaction](#export-and-interaction)).

## Table of Contents

- [Quick Start](#quick-start)
- [Basics](#basics)
- [Statistics](#statistics)
- [Grouping grammar](#grouping-grammar)
- [Coordinates and large data](#coordinates-and-large-data)
- [Export and interaction](#export-and-interaction)
- [Honesty notes](#honesty-notes)
- [See Also](#see-also)

## Quick Start

One complete, runnable class. Save as `QuickStart.java`, compile with the
library on the classpath, run — it writes `line.svg` and exits 0.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.svg.SvgPlot;

public class QuickStart {
    public static void main(String[] args) {
        SvgPlot p = Plots.ofSvg(640, 400);
        IVector x = Linalg.linspace(0, 10, 50);
        IVector y = x.sin();
        p.line(x, y).title("Sine").xlabel("x").ylabel("y").saveAsSvg("line.svg");
        System.out.println("done: line.svg");
    }
}
```

Build and run (adjust the classpath to your checkout):

```bash
javac -cp target/classes:$SLF4J QuickStart.java
java  -cp .:target/classes:$SLF4J QuickStart   # exit 0, writes line.svg
```

The chain is `line(...)` → `title(...)` → `xlabel(...)` → `ylabel(...)` →
`saveAsSvg(...)`. Every link here returns `SvgPlot` — the bare 2-argument
overloads `line(x, y)` and `scatter(x, y)`, the `title`/`xlabel`/`ylabel`
setters, and `saveAsSvg`/`saveAsPng` are covariant on `SvgPlot` — so the chain
stays typed `SvgPlot` end to end, which is why
`p.scatter(x, y).maxScatterPoints(...)` compiles. The hue / styleString /
`PlotStyle` overloads of `line`/`scatter` declare `IPlot`, as do `xscale`,
`yscale`, `legend`, and `saveAsPdf`; after one of those the chain drops to
`IPlot` and the SVG-only extras are lost.

## Basics

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(x, y).title("Line").xlabel("x").ylabel("y").saveAsSvg("line.svg");
```

`Plots.ofSvg(w, h)` is the preferred entry point (returns `SvgPlot`).
`Plots.of()` / `Plots.of(w, h)` return `IPlot` backed by the same SVG
implementation, so the basic chart calls behave identically.

The public constructor `new SvgPlot(w, h)` is also legitimate and is what
`Plots.ofSvg` delegates to. Prefer the factory for symmetry with the other
`Plots` entry points; use the constructor only when you specifically need a
`SvgPlot` typed local without the factory indirection.

## Statistics

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.boxplot(data).title("Box");
p.violinplot(data, labels);
p.hist(data, true);          // histogram + optional fitting line
p.ecdfplot(data);            // empirical CDF
p.regplot(x, y, true);       // OLS fit + 95% t-based confidence band
p.qqplot(data);
```

> **Caution — `histogram` vs `hist`:** the call shape
> `IPlot p = Plots.ofSvg(...); p.histogram(data, fittingLine);` does
> **not** compile. There is no `histogram(IVector, boolean)` anywhere in the
> API. Measured failure:
>
> ```
> error: cannot find symbol
>   method histogram(IVector,boolean)
>   location: variable p of type IPlot
> ```
>
> Working alternatives (both verified to compile and run):
>
> - `p.hist(data, true)` — `Chart2d.hist(IVector, boolean)`, available on
>   `IPlot`. The boolean is `fittingLine`.
> - Declare `SvgPlot p = Plots.ofSvg(...)`, then `p.histogram(data)` (1-arg)
>   or `p.histogram(data, bins)` (2-arg). **The 2-arg overload takes
>   `int bins`, not a boolean** — `p.histogram(data, 12)` is the histogram
>   with 12 bins.

`regplot(x, y, true)` draws an OLS mean-response 95% confidence band built on
the two-sided t distribution with residual `df = n - 2` (requires `n >= 3`).

## Grouping grammar

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.bar(xticks, y, hue);                       // hue = vertical grouped bars
p.scatter(x, y, hue);
p.pairplot(matrix, names, PairplotDiagonal.HIST, hue);
p.jointplot(x, y, JointplotMarginal.HIST, "reg");   // OLS line + t band
p.facetGrid(2, 2, true, false);              // shareX=true, shareY=false
p.subplot(0, 0).line(x, y);
```

`hue` is a `List<String>` of group labels — one label per data point for
`scatter`/`bar`, one per matrix row for `pairplot`. `PairplotDiagonal` and
`JointplotMarginal` are enums in `com.yishape.lab.math.plot`.

`facetGrid(rows, cols, shareX, shareY)` starts a facet layout;
`subplot(row, col)` positions the cursor, and the next chart call fills that
cell. `facetGrid` is **SVG-only** (see caution below).

## Coordinates and large data

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(tMillis, y).xscale(PlotAxisScale.TIME);   // epoch millis as time axis
p.line(x, y).yscale(PlotAxisScale.LOG);          // log Y axis
p.heatmap(bigMatrix);                            // auto block-mean aggregation
p.scatter(hugeX, hugeY).maxScatterPoints(2000);  // pixel-bucket downsampling
```

Time axis: pass epoch milliseconds as `x` and `xscale(PlotAxisScale.TIME)`.

Log axis: non-positive values are **not silently dropped** — they collapse to
the axis edge (clamped to `1e-300`) and a warning is logged at WARN level.
Check the data range before requesting a log axis.

`heatmap` aggregates large matrices by block-mean so the SVG stays one `<rect>`
per output cell instead of one per source cell (NaN blocks are ignored).

`maxScatterPoints(n)` sets a pixel-bucket downsampling cap for scatter series
(default 5000; `<= 0` removes the cap). This is **SVG-only**.

## Export and interaction

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(x, y);
p.saveAsSvg("a.svg");
p.saveAsPng("a.png");
p.saveAsPdf("a.pdf");
p.interactiveHtml(true).saveAsHtml("a.html");
String json = p.toJson();
```

`saveAsPdf` tries a Batik `PDFTranscoder` true-vector path first, then falls
back to a rasterized (Batik/PDFBox) single-page embed. With the standard
Maven dependency set the vector leg never fires: `batik-transcoder` 1.17 does
not ship `org.apache.batik.transcoder.pdf.PDFTranscoder`, so every
`saveAsPdf` call embeds a raster snapshot (measured `a.pdf` = 13920 bytes,
contains `/Subtype /Image`). The vector path needs the optional Batik
`PDFTranscoder`, which is not part of the shipped dependency set.

`interactiveHtml(true)` inlines minimal tooltip + wheel-zoom JavaScript.
The default (`false`) emits a strict-CSP static page with no inline script.

> **Caution — SVG-only methods:** `facetGrid(rows, cols, shareX, shareY)`,
> `maxScatterPoints(int)`, `interactiveHtml(boolean)`, and the
> `histogram(...)` overloads live on `SvgPlot`, not on `IPlot`. If the local
> is typed `IPlot p = Plots.ofSvg(...)` those calls do not compile. Declare
> `SvgPlot p = Plots.ofSvg(640, 400);` instead. Verified working sequence:
>
> ```java
> SvgPlot p = Plots.ofSvg(640, 400);
> p.hist(data, true);
> p.facetGrid(2, 2, true, false);
> p.maxScatterPoints(2000);
> p.interactiveHtml(true);
> ```

## Honesty notes

Measured on the SVG backend at library HEAD (compile + run probes):

| Call | Measured behavior |
|------|-------------------|
| `p.toJson()` | **Works** on the SVG backend. Returns a `ChartSpec` JSON object (measured payload length 2061 chars for a one-series line chart). Older notes claimed it throws `UnsupportedOperationException`; the `ChartExport` interface Javadoc is stale relative to the `SvgPlot.toJson()` implementation, which delegates to `ChartSpec.from(this).toJson()`. |
| `p.saveAsPdf(f)` | Raster PDF embed (measured 13920 bytes, contains `/Subtype /Image`). The vector leg requires the optional Batik `PDFTranscoder`, which `batik-transcoder` 1.17 does not ship. |
| `Plots.of()` | Default provider is SVG. Measured runtime class `com.yishape.lab.math.plot.svg.SvgPlot`. |
| `Plots.ofEcharts()` | Requires the optional `com.yishape.lab:yishape-plot-ext` artifact. Without it: `PlotException: Plot backend Echarts requires optional library yishape-plot-ext ...` |
| `Plots.ofJavaFx()` | Requires the optional `com.yishape.lab:yishape-plot-ext` artifact. Without it: `PlotException: Plot backend JavaFx requires optional library yishape-plot-ext ...` |

Empty-chart export: `saveAsPdf`, `toBase64Png`, and related export paths throw
`PlotException` on an empty chart rather than writing a blank file.

The project keeps internal capability-matrix and roadmap notes under
`private_docs/`. Those are not shipped with the library and are not linked
from this guide.

## See Also

- [Visualization-Plotting.md](Visualization-Plotting.md) — full `Plots` facade reference (themes, styles, 3D)
- [Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md) — longer worked examples
