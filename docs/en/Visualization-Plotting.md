# Data Visualization

**English** | [简体中文](../zh/Visualization-Plotting.md)

Charting through the **`Plots`** facade — 2D and 3D series on SVG, JavaFX, or
ECharts backends, with export to SVG / HTML / PNG / PDF and JSON.

## Table of Contents

- [Overview](#overview)
- [Reading Guide](#reading-guide)
- [Quick Start](#quick-start)
- [Core Classes](#core-classes)
  - [Plot Backends](#plot-backends)
  - [Plotting Factory Class](#plotting-factory-class)
  - [IPlot Interface](#iplot-interface)
  - [AxisTicks Class](#axisticks-class)
  - [PlotException Class](#plotexception-class)
- [Main Implementation Classes](#main-implementation-classes)
- [3D Data Visualization](#3d-data-visualization)
- [Basic Charts](#basic-charts)
  - [Line Charts](#line-charts)
  - [Scatter Charts](#scatter-charts)
  - [Pie Charts](#pie-charts)
  - [Bar Charts](#bar-charts)
  - [Histograms](#histograms)
- [Polar Coordinate Charts](#polar-coordinate-charts)
- [Statistical Charts](#statistical-charts)
  - [Box Plot](#box-plot)
  - [Violin Plot](#violin-plot)
  - [Candlestick Chart](#candlestick-chart)
- [Special Charts](#special-charts)
- [Enhanced Charts](#enhanced-charts)
  - [Heatmap](#heatmap)
  - [Radar Chart](#radar-chart)
  - [Gauge Chart](#gauge-chart)
- [Chart Configuration](#chart-configuration)
- [Output and Save](#output-and-save)
- [Style System](#style-system)
- [Performance Features](#performance-features)
- [Best Practices](#best-practices)
- [Notes](#notes)
- [Extensibility](#extensibility)
- [Application Scenarios](#application-scenarios)
- [Examples](#examples)
- [See Also](#see-also)

## Overview

The data visualization package provides powerful charting capabilities, supporting various chart types including basic charts, polar coordinate charts, statistical charts, and special charts. For **2D** plotting, **JavaFX**, **ECharts**, and **vector SVG** backends are available—see *Plot Backends* below. This package provides intuitive visualization support for mathematical calculations and data analysis, converting complex numerical data into easily understandable graphical representations.

## Reading Guide

This page is organized in reading order. **Complete signatures live in the source**:
[IPlot.java](../../src/main/java/com/yishape/lab/math/plot/IPlot.java),
[I3dPlot.java](../../src/main/java/com/yishape/lab/math/plot/I3dPlot.java),
[Plots.java](../../src/main/java/com/yishape/lab/math/plot/Plots.java).
Runnable examples: **[Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md)**.

| Section | Contents |
|------|------|
| Quick Start | Minimal example and the `Plots` factory |
| Core Classes | Backends (JavaFX / ECharts / SVG), `IPlot` method index, `AxisTicks`, `PlotException` |
| Main Implementation Classes – 3D Data Visualization | Four implementation classes + `I3dPlot` capabilities and comparison |
| Basic Charts – Enhanced Charts | Per-chart-type illustrations and examples |
| Chart Configuration – Output – Style System | Axes, ticks, export, `PlotStyle`, palettes, themes |

## Quick Start

Create a canvas with **`Plots.of(width, height)`**, draw series, then export.
The complete class below is the shortest path to a real chart; it uses the
built-in SVG backend (no extra dependency) and never calls `show()`, so it is
safe in headless environments.

```java
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;

public class PlotQuickStart {
    public static void main(String[] args) {
        // Sample data: sine wave over [0, 10]
        IDoubleVector x = Linalg.linspace(0.0, 10.0, 100);
        IDoubleVector y = x.map(v -> Math.sin(v));

        // Create an 800x600 canvas (SVG backend by default) and draw a line chart
        IPlot plot = Plots.of(800, 600)
                .title("Sine Wave")
                .xlabel("x")
                .ylabel("sin(x)")
                .line(x, y);

        // Save as SVG (vector output; do not call show() in headless environments)
        plot.saveAsSvg("sine_wave.svg");
        System.out.println("Saved sine_wave.svg");
        System.out.println("x length = " + x.length());
        System.out.println("y length = " + y.length());
        System.out.println("y[0] = " + y.get(0));
        System.out.println("y[25] ~ " + y.get(25));
    }
}
```

Measured on this machine (compiled with `javac` against `target/classes`,
run with exit code 0): `Saved sine_wave.svg`, `x length = 100`,
`y length = 100`, `y[0] = 0.0`, `y[25]` = 0.5780525851065732 (float;
`linspace(0, 10, 100)` point 25 is x ~ 2.52525, sin ~ 0.57805). The SVG
was written (5473 bytes).

### Dependency Configuration

The **yishape-math** core library ships the SVG backend (zero external dependencies).
For **ECharts** or **JavaFX** backends, add the optional `yishape-plot-ext` dependency:

```xml
<!-- Maven -->
<dependency>
    <groupId>com.yishape.lab</groupId>
    <artifactId>yishape-plot-ext</artifactId>
    <version>0.5.0</version>
</dependency>
```

#### SPI Auto-Discovery

`yishape-plot-ext` registers plotting backends automatically via the Java SPI
(Service Provider Interface) — **zero configuration**:

1. `yishape-plot-ext.jar` contains a `META-INF/services/com.yishape.lab.math.plot.IPlotProvider` file
2. When the JAR is on the classpath, `PlotFactory` discovers and registers `EchartsPlot` and `JavaFxPlot` through `ServiceLoader`
3. `Plots.ofEcharts()` / `Plots.ofJavaFx()` then use the registered backends directly

```java
// Prerequisite: yishape-plot-ext.jar on the classpath
// No manual registration — SPI handles it

// Use the Echarts backend directly
IPlot plot = Plots.ofEcharts(800, 600);

// Or set the global default
Plots.setProvider(PlotProvider.Echarts);
```

> **Note**: without the `yishape-plot-ext` dependency, calling `Plots.ofEcharts()` or
> `Plots.ofJavaFx()` throws `PlotException`.

---

### Basic Examples

```java
// Create a canvas (width 800 x height 600)
IPlot plot = Plots.of(800, 600);

// Line chart
IVector<Double> x = Linalg.linspace(0.0, 10.0, 100);
IVector<Double> y = x.map(v -> Math.sin(v));
Plots.line(x, y).show();  // Display sine wave

// Scatter chart
IVector<Double> xs = Linalg.randn(100);
IVector<Double> ys = xs.map(v -> v * 2.5 + Math.random() * 0.5);
Plots.scatter(xs, ys).show();

// Bar chart
IVector<Double> sales = Linalg.vector(new double[]{120, 75, 230, 180, 90});
Plots.bar(List.of("Mon", "Tue", "Wed", "Thu", "Fri"), sales).show();

// Histogram
IVector<Double> data = Linalg.randn(1000);
Plots.hist(data, true).show();  // true = show fitting curve

// Pie chart
IVector<Double> shares = Linalg.vector(new double[]{35, 25, 20, 12, 8});
Plots.pie(shares, List.of("A", "B", "C", "D", "E")).show();

// Box plot
IVector<Double> group1 = Linalg.randn(50).map(v -> v * 10 + 70);
Plots.boxplot(group1, List.of("Control")).show();

// Save as HTML (interactive, zoomable)
Plots.line(x, y).saveAsHtml("sine_wave.html");
```

#### Chart Gallery

The following showcases various chart types supported by YiShape-Math. Click on the images to view detailed usage examples:

##### Basic Charts

| Chart Type | Example | Description | Chart Type | Example | Description |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **Line Chart** | [![Single-vector line chart example](../images/line.png)](Visualization-Plotting.md#single-vector-line-chart) | Display data trends over time | **Multi-group Line Chart** | [![Multi-group line chart example](../images/line_multi.png)](Visualization-Plotting.md#multi-group-line-chart) | Compare data trends across different groups |
| **Scatter Chart** | [![Scatter chart example](../images/scatter.png)](Visualization-Plotting.md#basic-scatter-chart) | Display relationships between two variables | **Multi-group Scatter Chart** | [![Multi-group scatter chart example](../images/scatter_multi.png)](Visualization-Plotting.md#multi-group-scatter-chart) | Compare data distributions across different groups |
| **Pie Chart** | [![Pie chart example](../images/pie.png)](Visualization-Plotting.md#pie-charts) | Display proportion of each part to the whole | **Bar Chart** | [![Bar chart example](../images/bar.png)](Visualization-Plotting.md#basic-bar-chart) | Compare numerical values across different categories |
| **Grouped Bar Chart** | [![Grouped bar chart example](../images/grouped_bar.png)](Visualization-Plotting.md#grouped-bar-chart) | Multi-dimensional comparative analysis | **Histogram** | [![Histogram example](../images/hist.png)](Visualization-Plotting.md#histograms) | Display data distribution |

##### Polar Coordinate Charts

| Chart Type | Example | Description | Chart Type | Example | Description |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **Polar Bar Chart** | [![Polar bar chart example](../images/polar_bar.png)](Visualization-Plotting.md#polar-bar-chart) | Display bar charts in a polar coordinate system | **Polar Line Chart** | [![Polar line chart example](../images/polar_line.png)](Visualization-Plotting.md#polar-line-chart) | Display line charts in a polar coordinate system |
| **Polar Scatter Chart** | [![Polar scatter chart example](../images/polar_scatter.png)](Visualization-Plotting.md#polar-scatter-chart) | Display scatter charts in a polar coordinate system | | | |

##### Statistical Charts

| Chart Type | Example | Description | Chart Type | Example | Description |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **Single Group Box Plot** | [![Single group box plot example](../images/boxplot.png)](Visualization-Plotting.md#single-group-box-plot) | Display distribution characteristics and outliers of a single dataset | **Multi-group Box Plot** | [![Multi-group box plot example](../images/boxplot_multi.png)](Visualization-Plotting.md#multi-group-box-plot) | Compare distribution characteristics and outliers across multiple data groups |
| **Single Group Violin Plot** | [![Single group violin plot example](../images/violinplot.png)](Visualization-Plotting.md#single-group-violin-plot) | Display distribution shape and statistical features of a single dataset | **Multi-group Violin Plot** | [![Multi-group violin plot example](../images/violinplot_multi.png)](Visualization-Plotting.md#multi-group-violin-plot) | Compare distribution shapes and statistical features across multiple data groups |
| **Candlestick Chart** | [![Candlestick chart example](../images/candlestick.png)](Visualization-Plotting.md#candlestick-chart) | Display financial data including opening and closing prices | | | |

##### Special Charts

| Chart Type | Example | Description | Chart Type | Example | Description |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **Funnel Chart** | [![Funnel chart example](../images/funnel.png)](Visualization-Plotting.md#funnel-chart) | Display conversion rates at each stage of a process | **Sankey Diagram** | [![Sankey diagram example](../images/sankey.png)](Visualization-Plotting.md#sankey-diagram) | Display data flow between multiple nodes |
| **Sunburst Chart** | [![Sunburst chart example](../images/sunburst.png)](Visualization-Plotting.md#sunburst-chart) | Display proportional relationships in hierarchical data | **Theme River Chart** | [![Theme river chart example](../images/theme_river.png)](Visualization-Plotting.md#theme-river-chart) | Display trends of different themes in time series data |
| **Tree Chart** | [![Tree chart example](../images/tree.png)](Visualization-Plotting.md#tree-chart) | Display hierarchical structure data | **Treemap Chart** | [![Treemap chart example](../images/treemap.png)](Visualization-Plotting.md#treemap-chart) | Represent data volumes through rectangle sizes |
| **Graph Chart** | [![Graph chart example](../images/graph.png)](Visualization-Plotting.md#graph-chart) | Display connections between nodes | **Parallel Coordinates Chart** | [![Parallel coordinates chart example](../images/parallel.png)](Visualization-Plotting.md#parallel-coordinates-chart) | Display distribution and relationships of multi-dimensional data |

##### Enhanced Charts

| Chart Type | Example | Description | Chart Type | Example | Description |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **Heatmap** | [![Heatmap example](../images/heatmap.png)](Visualization-Plotting.md#heatmap) | Represent two-dimensional data magnitude through color intensity | **Radar Chart** | [![Radar chart example](../images/radar.png)](Visualization-Plotting.md#radar-chart) | Display distribution of multi-dimensional data |
| **Gauge Chart** | [![Gauge chart example](../images/gauge.png)](Visualization-Plotting.md#gauge-chart) | Display current values of single indicators | | | |

##### Extended 2D (`IPlot` extensions)

| API | Meaning |
|-----|------|
| `area` | Area chart |
| `step` | Step chart |
| `barh` | Horizontal bar chart |
| `barStacked` | Stacked bar chart |
| `errorbar` | Error bars |
| `scatter(..., sizes)` | Bubble scatter |
| `regplot` | Regression line (optional confidence band) |
| `kdeplot` | 1-D KDE |
| `pairplot` | Pair plot |
| `jointplot` | Joint distribution + marginals |
| `qqplot` | Q–Q plot |
| `lineWithSecondaryY` | Dual Y-axis curves |
| `subplots` / `subplot` | Subplot grid and selected subplot |

## Core Classes

### Plot Backends

For **2D** plotting, this library supports three backends, selected independently
(the latter two switch via the global Provider; SVG uses a dedicated factory and bypasses the Provider):

| Backend | Entry / Type | Dependency | Typical scenarios |
|------|----------------|------|------------|
| **SVG** | `Plots.ofSvg(...)` or `Plots.setProvider(PlotProvider.Svg)` then `Plots.of(...)` | yishape-math (built-in) | **No JavaFX graphics environment** (some CI, pure batch), true vector `.svg` (stays sharp when zoomed, editable), document/paper figures, server-side rendering sensitive to dependencies and startup cost |
| **JavaFX** | `Plots.ofJavaFx(...)` or `Plots.setProvider(PlotProvider.JavaFx)` then `Plots.of(...)` | yishape-plot-ext | Desktop apps, `show()` preview windows, JavaFX / Swing canvas integration; fullest default feature set. `saveAsSvg` on this backend is typically a **canvas snapshot wrapper** (unlike the pure-vector SVG backend) |
| **ECharts** | `Plots.ofEcharts(...)` or `Plots.setProvider(PlotProvider.Echarts)` then `Plots.of(...)` | yishape-plot-ext | In-browser **interaction** (zoom, tooltip, linked legends), `saveAsHtml` / `toJson` for front-end or embedded reports; suited to web delivery |

> **Note**: The JavaFX and ECharts backends require `yishape-plot-ext` on the classpath.

#### Backend Loading Mechanism

- **SVG**: created directly by `PlotFactory`, no extra dependency
- **JavaFX / ECharts**: discovered automatically via the **Java SPI (Service Provider Interface)**
  - `yishape-plot-ext.jar` contains `META-INF/services/com.yishape.lab.math.plot.IPlotProvider`
  - `PlotFactory.loadProviders()` uses `ServiceLoader` to scan and register providers
  - Loading is triggered automatically on the first call to `Plots.ofEcharts()` or `Plots.ofJavaFx()`

- **2D**: `Plots.setProvider(PlotProvider.JavaFx | Echarts | Svg)`, default **Svg**.
  Vector SVG is also available via the dedicated `Plots.ofSvg(...)` factory,
  without modifying the global Provider.
- **3D**: `Plots.setProvider3d(PlotProvider3d.JavaFx | EchartsGL)`, default **JavaFx** (desktop); EchartsGL is interactive WebGL for the web. (3D has no independent pure-SVG-geometry backend yet; JavaFX / ECharts GL remain the main options.)

### Plotting Factory Class

The `Plots` class provides static factory methods for creating various chart types, serving as the main entry point for plotting functionality. This class provides a concise API for quickly creating and configuring charts.

#### Main Factory Methods

```java
// Global backend (can be switched at any time)
Plots.setProvider(PlotProvider.JavaFx);    // or PlotProvider.Echarts
Plots.setProvider3d(Plots.PlotProvider3d.EchartsGL); // or PlotProvider3d.JavaFx

IPlot plot2d = Plots.of();
IPlot sized = Plots.of(800, 600);
IPlot themed = Plots.of(800, 600, "dark");

I3dPlot plot3d = Plots.of3d();
I3dPlot sized3 = Plots.of3d(800, 600);
I3dPlot themed3 = Plots.of3d(800, 600, "dark");

// Many static shortcuts also exist, e.g. Plots.line(x,y) — equivalent to chained calls
```

#### Usage Examples

```java
// Basic usage
IPlot plot = Plots.of(800, 600);
plot.setTitle("My Chart");
plot.line(x, y);
plot.show();

// Chained calls
Plots.of(800, 600)
    .title("Line Chart Demo") // Line Chart Demo
    .xlabel("X-axis") // X-axis
    .ylabel("Y-axis") // Y-axis
    .line(x, y)
    .show();

// Direct creation of specific charts
Plots.line(x, y).saveAsHtml("line_chart.html"); // Line chart
Plots.scatter(x, y).saveAsHtml("scatter_chart.html"); // Scatter chart
Plots.pie(data).saveAsHtml("pie_chart.html"); // Pie chart
Plots.boxplot(data).saveAsHtml("boxplot_chart.html"); // Box plot
Plots.violinplot(data).saveAsHtml("violin_chart.html"); // Violin plot
```

### IPlot Interface

`IPlot` is the 2D plotting contract; typical implementations are **`SvgPlot`** (default via `Plots.of` / `Plots.ofSvg`), **`JavaFxPlot`** (`Plots.ofJavaFx`), and **`EChartsPlot`** (`Plots.ofEcharts`).

The table below summarizes **representative method groups** — for the complete list see
[**IPlot.java**](../../src/main/java/com/yishape/lab/math/plot/IPlot.java).

| Category | Methods (excerpt) |
|------|----------------|
| Basic | `line`, `scatter`, `pie`, `bar`, `hist` and hue / style overloads |
| Polar | `polarBar`, `polarLine`, `polarScatter` |
| Statistical | `boxplot`, `violinplot`, `candlestick` |
| Relational | `funnel`, `sankey`, `sunburst`, `themeRiver`, `tree`, `treemap`, `graph`, `parallel` |
| Matrix / KPI | `heatmap`, `radar`, `gauge` |
| Extended 2D | `area`, `step`, `barh`, `barStacked`, `errorbar`, `scatter(x,y,sizes)`, `regplot`, `kdeplot`, `pairplot`, `jointplot`, `qqplot`, `lineWithSecondaryY`, `subplots`, `subplot` |
| Axes | `xscale`, `yscale`, `y2label` |
| Style / theme | `setDefaultStyle`, `setPalette`, `enableStyleSystem`, `enableThemeSystem`, `applyTheme`, `createGradientTheme`, `createMonochromeTheme` |
| Fluent view | `title`, `xlabel`, `ylabel`, `size`, `theme`, `show` |
| Export | `saveAsHtml`, `saveAsSvg`, `saveAsPng`, `toBase64Svg`, `toBase64Png`, `toHtml`, `toJson` |
| Imperative view | `setTitle`, `setXlabel`, `setYlabel`, `setXticks`, `setYticks`, `getWidth`, `getHeight`, `getTheme` |

Minimal chained example:

```java
import com.yishape.lab.math.plot.AxisTicks;
// ...
Plots.of(800, 600)
    .line(x, y, "C0-")
    .title("Demo")
    .saveAsHtml("demo.html");
```

### AxisTicks Class

The `AxisTicks` class is used to configure axis ticks and labels, providing flexible axis customization functionality.

```java
public class AxisTicks {
    // Constructors
    public AxisTicks();
    public AxisTicks(IVector tickValues);
    public AxisTicks(IVector tickValues, List<String> tickLabels);
    
    // Property access
    public IVector getTickValues();
    public void setTickValues(IVector tickValues);
    public List<String> getTickLabels();
    public void setTickLabels(List<String> tickLabels);
    
    // Utility methods
    public void addTickLabel(String label);
    public boolean hasTickValues();
    public boolean hasTickLabels();
}
```

### PlotException Class

`PlotException` is a specialized exception class used during the plotting process to handle various plotting errors and exceptional situations.

```java
public class PlotException extends RuntimeException {
    // Constructors
    public PlotException(String message);
    public PlotException(String message, Throwable cause);
    public PlotException(Throwable cause);
}
```

#### Exception Types

- **Data Validation Exceptions**: Thrown when input data does not meet requirements
- **Rendering Exceptions**: Thrown when errors occur during chart rendering
- **Configuration Exceptions**: Thrown when chart configuration parameters are invalid
- **File Operation Exceptions**: Thrown when errors occur during file save or read operations

#### Usage Example

```java
try {
    IPlot plot = Plots.of(800, 600);
    plot.line(x, y);
    plot.saveAsHtml("chart.html");
} catch (PlotException e) {
    System.err.println("Plotting error: " + e.getMessage()); // Plotting error
    // Handle plotting exceptions
} catch (Exception e) {
    System.err.println("Unknown error: " + e.getMessage()); // Unknown error
    // Handle other exceptions
}
```

---

## Main Implementation Classes

| Dimension | Class | Notes |
|------|-----|------|
| 2D | `JavaFxPlot` | JavaFX canvas; desktop `show()` |
| 2D | `EchartsPlot` | ECharts HTML / JSON |
| 2D | `SvgPlot` | Pure vector SVG elements; `Plots.ofSvg`; suited to no-JavaFX and true SVG export |
| 3D | `JavaFx3dPlot` | JavaFX 3D; `saveAsHtml` produces a page with a **PNG** snapshot |
| 3D | `Echarts3dPlot` | Roamable WebGL scene (ECharts/ECharts GL loaded from CDN) |

Older docs mentioned **`RerePlot`**, which **no longer exists** — use **`IPlot`** / **`I3dPlot`**.

## 3D Data Visualization

The 3D data visualization package provides rich three-dimensional chart drawing capabilities, supporting two implementation backends to meet different application scenario requirements.

### 3D Backend Selection

```java
// Default 3D backend is JavaFx (Plots.provider3d). Use EchartsGL for web / interactive.
I3dPlot plot = Plots.of3d(800, 600);

// Switch to the ECharts GL backend (web / interactive)
Plots.setProvider3d(Plots.PlotProvider3d.EchartsGL);
I3dPlot plot2 = Plots.of3d(800, 600);

// Switch to the JavaFX 3D backend (desktop apps)
Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
```

### 3D Core Interface

#### I3dPlot Interface

The `I3dPlot` contract and **full overloads** (including `PlotStyle` / style strings,
`route3d`, grouped `bar3d`, `radar3d` series names, and more) are in the source
[**I3dPlot.java**](../../src/main/java/com/yishape/lab/math/plot/I3dPlot.java).

| Category | API (excerpt) |
|------|-------------|
| Relational & distribution | `scatter3d`, `scatterBubble3d`, `line3d`, `density3d` |
| Statistical | `bar3d` (with `BarExtrusion3D`, `hue` grouping), `pie3d`, `hist3d`, `boxplot3d` |
| Surfaces & meshes | `surface3d`, `contour3d`, `wireframe3d`, `heatmap3d`, `waterfall3d`, `terrain3d`, `areaFill3d` |
| Vector fields | `vectorField3d`, `streamlines3d` |
| Relational / multi-dim | `graph3d`, `radar3d` |
| Style & theme | Same idea as 2D: `setDefaultStyle`, `applyTheme`, `setPalette`, `enableThemeSystem`, … |
| View & export | `title`, `xlabel`, `ylabel`, `zlabel`, `size`, `theme`, `show`, `saveAsHtml`, `toHtml`, `toJson` |

> **Backend differences**: `Echarts3dPlot.saveAsHtml` / `toHtml` produce an interactive GL page
> (requires loading ECharts/ECharts GL from a CDN); `JavaFx3dPlot.saveAsHtml` embeds a **PNG snapshot**
> in HTML, and `show()` opens a desktop Stage. For large scatter data, downsample first or use
> `Plots.setProvider3d(EchartsGL)`.

### 3D Bar Extrusion Shapes

```java
public enum BarExtrusion3D {
    BOX,        // Box column (default)
    CYLINDER,   // Cylinder
    CONE        // Cone
}
```

### 3D Chart Usage Examples

#### Basic 3D Scatter Plot

```java
// Generate 3D data
IVector<Double> x = Linalg.randn(100);
IVector<Double> y = Linalg.randn(100);
IVector<Double> z = Linalg.randn(100);

// Create 3D scatter plot (ECharts GL backend, interactive)
Plots.of3d(800, 600)
    .scatter3d(x, y, z)
    .title("3D Gaussian Cloud")
    .xlabel("X")
    .ylabel("Y")
    .zlabel("Z")
    .saveAsHtml("scatter3d.html");  // Generate interactive web chart
```

#### 3D Scatter with Hue

```java
IVector<Double> x = Linalg.vector(IntStream.range(0, 60).mapToDouble(i -> i).toArray());
IVector<Double> y = Linalg.vector(IntStream.range(0, 60).mapToDouble(i -> Math.sin(i * 0.1)).toArray());
IVector<Double> z = Linalg.vector(IntStream.range(0, 60).mapToDouble(i -> i * 0.5).toArray());
List<String> hue = IntStream.range(0, 60).mapToObj(i -> "Group" + (i % 3)).toList();

Plots.of3d(800, 600, "dark")
    .scatter3d(x, y, z, hue)
    .title("3D Spiral with Groups")
    .saveAsHtml("scatter3d_hue.html");
```

#### 3D Surface Plot

```java
// Create mesh grid data
int nx = 30, ny = 25;
IVector<Double> x = Linalg.vector(IntStream.range(0, nx).mapToDouble(i -> i * 0.2).toArray());
IVector<Double> y = Linalg.vector(IntStream.range(0, ny).mapToDouble(j -> j * 0.2).toArray());

// Compute Z values
double[][] zd = new double[nx][ny];
for (int i = 0; i < nx; i++) {
    for (int j = 0; j < ny; j++) {
        zd[i][j] = Math.sin(x.get(i) * 2) * Math.cos(y.get(j) * 2);
    }
}
IMatrix<Double> z = Linalg.matrix(zd);

Plots.of3d(900, 700, "dark")
    .surface3d(x, y, z)
    .title("3D Surface: z = sin(2x) * cos(2y)")
    .saveAsHtml("surface3d.html");
```

#### 3D Bar Chart

```java
List<String> categories = List.of("Product A", "Product B", "Product C", "Product D");
IVector<Double> values = Linalg.vector(new double[]{120, 200, 150, 80});

// BOX column (default)
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.BOX)
    .title("3D Bar Chart - Box Style")
    .saveAsHtml("bar3d_box.html");

// CYLINDER column
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.CYLINDER)
    .title("3D Bar Chart - Cylinder Style")
    .saveAsHtml("bar3d_cylinder.html");

// CONE column
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.CONE)
    .title("3D Bar Chart - Cone Style")
    .saveAsHtml("bar3d_cone.html");
```

#### 3D Vector Field

```java
// Create mesh sample points
int g = 5;
int n = g * g * g;
double[] x = new double[n];
double[] y = new double[n];
double[] z = new double[n];
double[] u = new double[n];
double[] v = new double[n];
double[] w = new double[n];

int idx = 0;
for (int i = 0; i < g; i++) {
    for (int j = 0; j < g; j++) {
        for (int k = 0; k < g; k++) {
            x[idx] = i * 0.6;
            y[idx] = j * 0.6;
            z[idx] = k * 0.5;
            u[idx] = Math.sin(y[idx]);
            v[idx] = -Math.cos(x[idx]);
            w[idx] = 0.15;
            idx++;
        }
    }
}

Plots.of3d(800, 600, "dark")
    .vectorField3d(
        Linalg.vector(x), Linalg.vector(y), Linalg.vector(z),
        Linalg.vector(u), Linalg.vector(v), Linalg.vector(w)
    )
    .title("3D Vector Field")
    .saveAsHtml("vectorfield3d.html");
```

### 3D Performance Optimization

> **Caution**: `scatter3d` at HEAD draws **one point per sample** — there is no
> automatic 2000-threshold / 5000-point downsampling on the 3D path (earlier
> revisions of this page claimed both; neither appears in `I3dPlot.scatter3d`
> or in `yishape-math` sources). The 5000 default that does exist is
> `ChartConfig.maxScatterPoints` for **2D SVG** scatter pixel-bucket decimation
> (`SvgPlot.maxScatterPoints(int)` to change it). For large 3D scatters,
> downsample on the data side before plotting, as below.

```java
// Downsample on the data side before plotting (no automatic 3D decimation)
IVector<Double> x = Linalg.randn(10000);
IVector<Double> y = Linalg.randn(10000);
IVector<Double> z = Linalg.randn(10000);
IVector<Double> x1k = x.slice(0, 10000, 10);   // every 10th point
IVector<Double> y1k = y.slice(0, 10000, 10);
IVector<Double> z1k = z.slice(0, 10000, 10);

Plots.of3d(800, 600)
    .scatter3d(x1k, y1k, z1k)
    .title("Large Dataset (manually decimated)")
    .saveAsHtml("large_scatter3d.html");
```

### 3D Theme System

```java
// Use a preset theme
Plots.of3d(800, 600, "dark")     // Dark theme
    .scatter3d(x, y, z)
    .saveAsHtml("dark_theme.html");

Plots.of3d(800, 600, "futuristic")  // Futuristic theme
    .scatter3d(x, y, z)
    .saveAsHtml("futuristic_theme.html");

// JavaFX 3D backend supports custom material and lighting config (needs yishape-plot-ext)
Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
JavaFx3dPlot plot = (JavaFx3dPlot) Plots.of3d(800, 600);
plot.scatter3d(x, y, z).show();
```

### 3D Chart Features Comparison

|Feature | JavaFX 3D | ECharts GL |
|--------------|-----------|------------|
|Interaction |Desktop mouse drag |Web mouse+touch |
|Export Format |PNG snapshot |Interactive HTML |
|Performance |Needs sampling for large data |WebGL hardware acceleration |
|Deployment |Desktop app |Web browser |
|Rotate/Zoom |Supported |Supported |
|Legend |2D overlay |Native support |
|Tooltip |Supported |Native support |

## Basic Charts

### Line Charts

Line charts are used to display data trends over time or other continuous variables, and are one of the most commonly used chart types in data visualization.

#### Single Vector Line Chart

Using index as X-axis, suitable for displaying trends of a single data series.

![Single-vector line chart example](../images/line.png)

```java
// Create line chart (using index as X-axis)
IPlot plot = Plots.of(800, 600);
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.line(y);
plot.setTitle("Single Vector Line Chart");
plot.saveAsHtml("single_line_chart.html");
```

#### Two Vector Line Chart

Specify X and Y axis data, suitable for displaying relationships between two variables.

```java
// Create line chart (specify X and Y axis data)
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.line(x, y);
plot.setTitle("Two Vector Line Chart");
plot.setXlabel("Time");
plot.setYlabel("Value");
plot.saveAsHtml("chart.html");
```

#### Multi-group Line Chart

Use hue parameter to group multiple lines, suitable for comparing data trends across different groups.

![Multi-group line chart example](../images/line_multi.png)

```java
// Create multi-group line chart
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
List<String> hue = Arrays.asList("Group A", "Group A", "Group A", "Group A", "Group A", 
                                "Group B", "Group B", "Group B", "Group B", "Group B");
plot.line(x, y, hue);
plot.setTitle("Multi-group Line Chart");
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create line chart using fluent API
IPlot plot = Plots.of(800, 600, "dark")
    .title("Sales Trend Chart", "Monthly Sales Data for 2024") // Sales Trend Chart, Monthly Sales Data for 2024
    .xlabel("Month") // Month
    .ylabel("Sales Amount (10k RMB)") // Sales Amount (10k RMB)
    .line(x, y)
    .show();
```

### Scatter Charts

Scatter charts are used to display relationships between two continuous variables, providing intuitive visualization of data distribution patterns and correlations.

#### Basic Scatter Chart

Display basic relationships between two variables, suitable for correlation analysis.

![Scatter chart example](../images/scatter.png)

```java
// Create scatter chart
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.scatter(x, y);
plot.setTitle("Scatter Chart"); // Scatter Chart
plot.saveAsHtml("chart.html"); // Scatter chart
```

#### Multi-group Scatter Chart

Use different colors or shapes to distinguish data points from different groups, suitable for comparative analysis.

![Multi-group scatter chart example](../images/scatter_multi.png)

```java
// Create multi-group scatter chart
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
List<String> hue = Arrays.asList("Category A", "Category A", "Category A", "Category A", "Category A", // Category A
                                "Category B", "Category B", "Category B", "Category B", "Category B"); // Category B
plot.scatter(x, y, hue);
plot.setTitle("Multi-group Scatter Chart"); // Multi-group Scatter Chart
plot.saveAsHtml("chart.html"); // Multi-group scatter chart
```

#### Fluent API Example

```java
// Create scatter chart using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Height-Weight Relationship", "Height-Weight Distribution by Age Group") // Height-Weight Relationship, Height-Weight Distribution by Age Group
    .xlabel("Height (cm)") // Height (cm)
    .ylabel("Weight (kg)") // Weight (kg)
    .scatter(height, weight)
    .show();
```

### Pie Charts

Pie charts are used to display the proportion of each part to the whole, suitable for visualizing categorical data.

![Pie chart example](../images/pie.png)

```java
// Create pie chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{30, 25, 20, 15, 10});
plot.pie(data);
plot.setTitle("Pie Chart"); // Pie Chart
plot.saveAsHtml("chart.html"); // Pie chart
```

#### Fluent API Example

```java
// Create pie chart using fluent API
IPlot plot = Plots.of(600, 600)
    .title("Market Share Distribution", "Market Share by Product Line in 2024") // Market Share Distribution, Market Share by Product Line in 2024
    .pie(marketShare)
    .show();
```

### Bar Charts

Bar charts are used to compare numerical values across different categories, and are one of the most commonly used chart types in data visualization.

#### Basic Bar Chart

Display single-dimensional data comparison, suitable for visualizing categorical data.

![Bar chart example](../images/bar.png)

```java
// Create bar chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.bar(data);
plot.setTitle("Bar Chart"); // Bar Chart
plot.saveAsHtml("chart.html"); // Bar chart
```

#### Grouped Bar Chart

Use hue parameter to group multiple series of data, suitable for multi-dimensional comparative analysis.

![Grouped bar chart example](../images/grouped_bar.png)

```java
// Create grouped bar chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> hue = Arrays.asList("Group A", "Group B", "Group A", "Group B", "Group A");
plot.bar(data, hue);
plot.setTitle("Grouped Bar Chart");
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create bar chart using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Sales Performance Comparison", "Quarterly Sales Data for 2024") // Sales Performance Comparison, Quarterly Sales Data for 2024
    .xlabel("Quarter") // Quarter
    .ylabel("Sales Amount (10k RMB)") // Sales Amount (10k RMB)
    .bar(salesData)
    .show();
```

### Histograms

Histograms are used to display data distribution, providing intuitive visualization of data central tendency and dispersion.

![Histogram example](../images/hist.png)

```java
// Create histogram (with fitting line)
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8});
plot.hist(data, true); // true means show normal distribution fitting line
plot.setTitle("Histogram"); // Histogram
plot.setXlabel("Value Range"); // Value range
plot.setYlabel("Frequency"); // Frequency
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create histogram using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Data Distribution Histogram", "Normal Distribution Fitting of Sample Data") // Data Distribution Histogram, Normal Distribution Fitting of Sample Data
    .xlabel("Value Range") // Value Range
    .ylabel("Frequency") // Frequency
    .hist(data, true)
    .show();
```

## Polar Coordinate Charts

Polar coordinate charts use polar coordinate system to display data, suitable for periodic data or scenarios where data needs to be displayed from center outward. Polar coordinate charts represent data through angles and radii, particularly suitable for displaying data with periodic characteristics.

### Polar Chart Features

- **Angle Axis**: Represents data categories or time dimensions
- **Radius Axis**: Represents data magnitude or values
- **Periodic Display**: Suitable for displaying data with periodic characteristics
- **Visual Impact**: Provides unique visual effects to enhance data expression

### Polar Bar Chart

Display bar charts in polar coordinate system, suitable for visualizing periodic data.

![Polar bar chart example](../images/polar_bar.png)

```java
// Create polar bar chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E"); // Category A, B, C, D, E
plot.polarBar(data, categories);
plot.setTitle("Polar Bar Chart"); // Polar Bar Chart
plot.saveAsHtml("chart.html"); // Polar bar chart
```

#### Fluent API Example

```java
// Create polar bar chart using fluent API
IPlot plot = Plots.of(600, 600)
    .title("Wind Rose Chart", "24-hour Wind Direction Distribution") // Wind Rose Chart, 24-hour Wind Direction Distribution
    .polarBar(windData, directions)
    .show();
```

### Polar Line Chart

Display line charts in polar coordinate system, suitable for visualizing periodic trend data.

![Polar line chart example](../images/polar_line.png)

```java
// Create polar line chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E");
plot.polarLine(data, categories);
plot.setTitle("Polar Line Chart");
plot.saveAsHtml("chart.html");
```

### Polar Scatter Chart

Display scatter charts in polar coordinate system, suitable for visualizing polar coordinate data distribution.

![Polar scatter chart example](../images/polar_scatter.png)

```java
// Create polar scatter chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E"); // Category A, B, C, D, E
plot.polarScatter(data, categories);
plot.setTitle("Polar Scatter Chart"); // Polar Scatter Chart
plot.saveAsHtml("chart.html"); // Polar scatter chart
```

## Statistical Charts

Statistical charts are used to display statistical characteristics of data, including distribution, outliers, trends, and other statistical information. These charts help analyze statistical properties of data and identify data patterns and anomalies.

### Statistical Chart Features

- **Data Distribution**: Display data distribution characteristics and central tendency
- **Outlier Detection**: Identify outliers and anomalous values in data
- **Statistical Indicators**: Display statistical indicators such as mean, median, quartiles
- **Comparative Analysis**: Support statistical comparison of multiple data groups

### Box Plot

Box plots are used to display data distribution characteristics, including median, quartiles, outliers, and other statistical information.

#### Single Group Box Plot

Display distribution of a single dataset, including median, quartiles, outliers, and other key statistical information.

![Single group box plot example](../images/boxplot.png)

```java
// Create single group box plot
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
plot.boxplot(data);
plot.setTitle("Single Group Box Plot", "Statistical Feature Analysis of Data Distribution"); // Single Group Box Plot, Statistical Feature Analysis of Data Distribution
plot.setXlabel("Dataset"); // Dataset
plot.setYlabel("Value"); // Value
plot.saveAsHtml("single_boxplot.html"); // Single group box plot
```

#### Multi-group Box Plot

Compare distributions of multiple data groups, suitable for comparative analysis of statistical characteristics across different groups.

![Multi-group box plot example](../images/boxplot_multi.png)

```java
// Create multi-group box plot
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                     2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
List<String> labels = Arrays.asList("Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", // Group A
                                   "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B"); // Group B
plot.boxplot(data, labels);
plot.setTitle("Multi-group Box Plot Comparison", "Comparative Analysis of Data Distribution by Groups"); // Multi-group Box Plot Comparison, Comparative Analysis of Data Distribution by Groups
plot.setXlabel("Group"); // Group
plot.setYlabel("Value"); // Value
plot.saveAsHtml("multi_boxplot.html"); // Multi-group box plot
```

#### Fluent API Example

```java
// Create single group box plot using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Data Distribution Box Plot", "Data Distribution of Various Indicators") // Data Distribution Box Plot, Data Distribution of Various Indicators
    .xlabel("Indicator") // Indicator
    .ylabel("Value") // Value
    .boxplot(data)
    .show();

// Create multi-group box plot using fluent API
IPlot multiPlot = Plots.of(800, 600)
    .title("Multi-group Data Distribution Comparison", "Statistical Feature Comparison by Groups") // Multi-group Data Distribution Comparison, Statistical Feature Comparison by Groups
    .xlabel("Group") // Group
    .ylabel("Value") // Value
    .boxplot(data, labels)
    .show();
```

### Violin Plot

Violin plots combine the characteristics of box plots and density plots, displaying both data distribution shape and statistical features, suitable for data distribution visualization analysis.

#### Single Group Violin Plot

Display distribution of a single dataset, including density curves and box plot information.

![Single group violin plot example](../images/violinplot.png)

```java
// Create violin plot
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
plot.violinplot(data);
plot.setTitle("Data Distribution Violin Plot", "Display distribution shape and statistical features");
plot.setXlabel("Value");
plot.setYlabel("Density");
plot.saveAsHtml("violin_plot.html");
```

#### Multi-group Violin Plot

Compare distributions of multiple data groups, suitable for comparative analysis.

![Multi-group violin plot example](../images/violinplot_multi.png)

```java
// Create multi-group violin plot
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                     2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
List<String> labels = Arrays.asList("Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A",
                                   "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B");
plot.violinplot(data, labels);
plot.setTitle("Multi-group Data Distribution Comparison", "Comparative Analysis of Data Distribution by Groups");
plot.setXlabel("Group");
plot.setYlabel("Density");
plot.saveAsHtml("multi_violin_plot.html");
```

#### Fluent API Example

```java
// Create violin plot using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Data Distribution Analysis", "Violin plot showing distribution features")
    .xlabel("Value")
    .ylabel("Density")
    .violinplot(data)
    .show();
```

### Candlestick Chart

Candlestick charts are used to display financial data including opening, closing, highest, and lowest prices, commonly used in financial analysis.

![Candlestick chart example](../images/candlestick.png)

```java
// Create candlestick chart
IPlot plot = Plots.of(800, 600);
// Data format: [open, close, low, high]
double[][] candlestickArray = {
    {100, 110, 95, 115},
    {110, 120, 105, 125},
    {120, 115, 110, 130},
    {115, 125, 110, 135},
    {125, 130, 120, 140}
};
IMatrix<Double> candlestickData = Linalg.matrix(candlestickArray);
List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");
plot.candlestick(candlestickData, dates);
plot.setTitle("Candlestick Chart");
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create candlestick chart using fluent API
IPlot plot = Plots.of(1000, 600)
    .title("Stock Price Candlestick Chart", "Stock price trend in January 2024")
    .xlabel("Date")
    .ylabel("Price (RMB)")
    .candlestick(priceData, dates)
    .show();
```

## Special Charts

Special charts are used to display complex data relationships and hierarchical structures, including processes, networks, hierarchies, and other special data visualization needs. These charts can handle complex data structures and provide intuitive visualization effects.

### Special Chart Features

- **Complex Relationships**: Display complex relationships between data
- **Hierarchical Structure**: Support multi-level tree and nested structures
- **Process Display**: Clearly display data flow and transformation processes
- **High Interactivity**: Provide rich interactive features and dynamic effects

### Funnel Chart

Funnel charts are used to display conversion rates at each stage of a process, suitable for analyzing user behavior paths.

![Funnel chart example](../images/funnel.png)

```java
// Create funnel chart
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{100, 80, 60, 40, 20});
List<String> labels = Arrays.asList("Visit", "Register", "Purchase", "Payment", "Complete");
plot.funnel(data, labels);
plot.setTitle("Funnel Chart");
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create funnel chart using fluent API
IPlot plot = Plots.of(800, 600)
    .title("User Conversion Funnel", "Conversion flow from visit to purchase")
    .funnel(conversionData, stages)
    .show();
```

### Sankey Diagram

Sankey diagrams are used to display data flow between multiple nodes, suitable for analyzing data flow and transformation relationships.

![Sankey diagram example](../images/sankey.png)

```java
// Create Sankey diagram
IPlot plot = Plots.of(800, 600);

// Create node data
List<Map<String, Object>> nodes = new ArrayList<>();
nodes.add(createNode("source1", "Source 1"));
nodes.add(createNode("source2", "Source 2"));
nodes.add(createNode("target1", "Target 1"));
nodes.add(createNode("target2", "Target 2"));

// Create link data
List<Map<String, Object>> links = new ArrayList<>();
links.add(createLink("source1", "target1", 10));
links.add(createLink("source1", "target2", 20));
links.add(createLink("source2", "target1", 15));
links.add(createLink("source2", "target2", 25));

plot.sankey(nodes, links);
plot.setTitle("Sankey Chart");
plot.saveAsHtml("chart.html");

// Helper methods
private static Map<String, Object> createNode(String id, String name) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    return node;
}

private static Map<String, Object> createLink(String source, String target, int value) {
    Map<String, Object> link = new HashMap<>();
    link.put("source", source);
    link.put("target", target);
    link.put("value", value);
    return link;
}
```

#### Fluent API Example

```java
// Create Sankey diagram using fluent API
IPlot plot = Plots.of(1000, 600)
    .title("Data Flow Diagram", "Data flow between systems")
    .sankey(nodes, links)
    .show();
```

### Sunburst Chart

Sunburst charts are used to display proportional relationships in hierarchical data, suitable for showing distribution of tree-structured data.

![Sunburst chart example](../images/sunburst.png)

```java
// Create sunburst chart
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> sunburstData = new ArrayList<>();
sunburstData.add(createSunburstNode("root", "Root Node", 100));
sunburstData.add(createSunburstNode("child1", "Child Node 1", 60, "root"));
sunburstData.add(createSunburstNode("child2", "Child Node 2", 40, "root"));
sunburstData.add(createSunburstNode("grandchild1", "Grandchild Node 1", 30, "child1"));
sunburstData.add(createSunburstNode("grandchild2", "Grandchild Node 2", 30, "child1"));

plot.sunburst(sunburstData);
plot.setTitle("Sunburst Chart");
plot.saveAsHtml("chart.html");

// Helper method
private static Map<String, Object> createSunburstNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### Fluent API Example

```java
// Create sunburst chart using fluent API
IPlot plot = Plots.of(800, 800)
    .title("Organization Chart", "Headcount distribution across departments")
    .sunburst(orgData)
    .show();
```

### Theme River Chart

Theme river charts are used to display trends of different themes in time series data, suitable for analyzing multi-dimensional time data.

![Theme river chart example](../images/theme_river.png)

```java
// Create theme river chart
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> themeRiverData = new ArrayList<>();
themeRiverData.add(createThemeRiverNode("2024-01-01", "Category A", 10));
themeRiverData.add(createThemeRiverNode("2024-01-01", "Category B", 20));
themeRiverData.add(createThemeRiverNode("2024-01-02", "Category A", 15));
themeRiverData.add(createThemeRiverNode("2024-01-02", "Category B", 25));

List<String> categories = Arrays.asList("Category A", "Category B");
plot.themeRiver(themeRiverData, categories);
plot.setTitle("Theme River Chart");
plot.saveAsHtml("chart.html");

// Helper method
private static Map<String, Object> createThemeRiverNode(String time, String category, int value) {
    Map<String, Object> node = new HashMap<>();
    node.put("time", time);
    node.put("category", category);
    node.put("value", value);
    return node;
}
```

#### Fluent API Example

```java
// Create theme river chart using fluent API
IPlot plot = Plots.of(1200, 600)
    .title("News Popularity Trend", "Popularity changes of news by topic")
    .themeRiver(newsData, topics)
    .show();
```

### Tree Chart

Tree charts are used to display hierarchical structure data, suitable for showing organizational structures, classification systems, and other tree-structured data.

![Tree chart example](../images/tree.png)

```java
// Create tree chart
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> treeData = new ArrayList<>();
treeData.add(createTreeNode("root", "Root Node", 100));
treeData.add(createTreeNode("child1", "Child Node 1", 60, "root"));
treeData.add(createTreeNode("child2", "Child Node 2", 40, "root"));
treeData.add(createTreeNode("grandchild1", "Grandchild Node 1", 30, "child1"));

plot.tree(treeData);
plot.setTitle("Tree Chart"); // Tree Chart
plot.saveAsHtml("chart.html"); // Tree chart

// Helper method
private static Map<String, Object> createTreeNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### Fluent API Example

```java
// Create tree chart using fluent API
IPlot plot = Plots.of(1000, 800)
    .title("Decision Tree", "Machine Learning Decision Tree Model") // Decision Tree, Machine Learning Decision Tree Model
    .tree(decisionTreeData)
    .show();
```

### Treemap Chart

Treemap charts are used to display proportional relationships in hierarchical data, with rectangle sizes representing data volumes, suitable for showing distribution of categorical data.

![Treemap chart example](../images/treemap.png)

```java
// Create treemap chart
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> treemapData = new ArrayList<>();
treemapData.add(createTreemapNode("root", "Root Node", 100)); // Root Node
treemapData.add(createTreemapNode("child1", "Child Node 1", 60, "root")); // Child Node 1
treemapData.add(createTreemapNode("child2", "Child Node 2", 40, "root")); // Child Node 2

plot.treemap(treemapData);
plot.setTitle("Treemap Chart"); // Treemap Chart
plot.saveAsHtml("chart.html"); // Treemap chart

// Helper method
private static Map<String, Object> createTreemapNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### Fluent API Example

```java
// Create treemap chart using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Market Share Distribution", "Market Share Comparison by Product Line") // Market Share Distribution, Market Share Comparison by Product Line
    .treemap(marketShareData)
    .show();
```

### Graph Chart

Graph charts are used to display connections between nodes, suitable for network analysis, social networks, and other scenarios.

![Graph chart example](../images/graph.png)

```java
// Create graph chart
IPlot plot = Plots.of(800, 600);

// Create node data
List<Map<String, Object>> nodes = new ArrayList<>();
nodes.add(createGraphNode("node1", "Node 1")); // Node 1
nodes.add(createGraphNode("node2", "Node 2")); // Node 2
nodes.add(createGraphNode("node3", "Node 3")); // Node 3

// Create link data
List<Map<String, Object>> links = new ArrayList<>();
links.add(createGraphLink("node1", "node2", 10));
links.add(createGraphLink("node2", "node3", 15));
links.add(createGraphLink("node1", "node3", 20));

plot.graph(nodes, links);
plot.setTitle("Graph Chart"); // Relationship Chart
plot.saveAsHtml("chart.html");

// Helper methods
private static Map<String, Object> createGraphNode(String id, String name) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    return node;
}

private static Map<String, Object> createGraphLink(String source, String target, int value) {
    Map<String, Object> link = new HashMap<>();
    link.put("source", source);
    link.put("target", target);
    link.put("value", value);
    return link;
}
```

#### Fluent API Example

```java
// Create graph chart using fluent API
IPlot plot = Plots.of(1000, 800)
    .title("Social Network Graph", "User relationship network analysis")
    .graph(users, relationships)
    .show();
```

### Parallel Coordinates Chart

Parallel coordinates charts are used to display distribution and relationships of multi-dimensional data, suitable for visualization analysis of high-dimensional data.

![Parallel coordinates chart example](../images/parallel.png)

```java
// Create parallel coordinates chart
IPlot plot = Plots.of(800, 600);

// Create data matrix
double[][] dataArray = {
    {1, 2, 3, 4},
    {2, 3, 4, 5},
    {3, 4, 5, 6},
    {4, 5, 6, 7}
};
IMatrix<Double> data = Linalg.matrix(dataArray);
List<String> dimensions = Arrays.asList("Dim 1", "Dim 2", "Dim 3", "Dim 4");

plot.parallel(data, dimensions);
plot.setTitle("Parallel Coordinates Chart"); // Parallel Coordinates Chart
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create parallel coordinates chart using fluent API
IPlot plot = Plots.of(1200, 600)
    .title("Multi-dimensional Data Distribution", "Distribution of data along each dimension")
    .parallel(multiDimData, dimensionNames)
    .show();
```

## Enhanced Charts

Enhanced charts provide more advanced visualization capabilities, including heatmaps, radar charts, gauges, and other professional chart types. These charts are suitable for professional data analysis and business intelligence scenarios.

### Enhanced Chart Features

- **Professional Analysis**: Provides professional-level data analysis capabilities
- **Multi-dimensional Display**: Supports visualization of multi-dimensional data
- **Real-time Monitoring**: Supports real-time data monitoring and KPI display
- **Rich Interaction**: Provides rich interaction features and customization options

### Heatmap

Heatmaps are used to display distribution of two-dimensional data, with color intensity representing data magnitude, suitable for correlation analysis.

![Heatmap example](../images/heatmap.png)

```java
// Create heatmap
IPlot plot = Plots.of(800, 600);

// Create 2D data matrix
double[][] heatmapArray = {
    {1, 2, 3, 4},
    {2, 3, 4, 5},
    {3, 4, 5, 6},
    {4, 5, 6, 7}
};
IMatrix<Double> data = Linalg.matrix(heatmapArray);
List<String> xLabels = Arrays.asList("X1", "X2", "X3", "X4");
List<String> yLabels = Arrays.asList("Y1", "Y2", "Y3", "Y4");

plot.heatmap(data, xLabels, yLabels);
plot.setTitle("Heatmap"); // Heatmap
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create heatmap using fluent API
IPlot plot = Plots.of(800, 600)
    .title("Correlation Heatmap", "Correlation analysis among indicators")
    .heatmap(correlationMatrix, xLabels, yLabels)
    .show();
```

### Radar Chart

Radar charts are used to display distribution of multi-dimensional data, suitable for multi-indicator comparative analysis.

![Radar chart example](../images/radar.png)

```java
// Create radar chart
IPlot plot = Plots.of(800, 600);

IVector<Double> data = Linalg.vector(new double[]{80, 90, 70, 85, 95, 75});
List<String> indicators = Arrays.asList("Indicator 1", "Indicator 2", "Indicator 3", "Indicator 4", "Indicator 5", "Indicator 6");

plot.radar(data, indicators);
plot.setTitle("Radar Chart"); // Radar Chart
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create radar chart using fluent API
IPlot plot = Plots.of(600, 600)
    .title("Skill Radar Chart", "Skill capability assessment")
    .radar(skillScores, skillNames)
    .show();
```

### Gauge Chart

Gauge charts are used to display current values of single indicators, suitable for monitoring dashboards and KPI display.

![Gauge chart example](../images/gauge.png)

```java
// Create gauge chart
IPlot plot = Plots.of(800, 600);

double value = 75.5f;
double max = 100.0f;
double min = 0.0f;

plot.gauge(value, max, min);
plot.setTitle("Gauge Chart"); // Gauge Chart
plot.saveAsHtml("chart.html");
```

#### Fluent API Example

```java
// Create gauge chart using fluent API
IPlot plot = Plots.of(400, 400)
    .title("System Performance Monitor", "Real-time CPU usage monitor")
    .gauge(cpuUsage, 100.0f, 0.0f)
    .show();
```

## Chart Configuration

### Basic Configuration

```java
IPlot plot = Plots.of(800, 600, "dark"); // Set size and theme

// Set title
plot.setTitle("Chart Title"); // Chart title
plot.setTitle("Main Title", "Subtitle"); // Main title, subtitle

// Set axis labels
plot.setXlabel("X-axis label"); // X-axis label
plot.setYlabel("Y-axis label"); // Y-axis label

// Set axis ticks (JavaFX / ECharts backends only -- see caution below)
AxisTicks xTicks = new AxisTicks();
xTicks.setTickValues(Linalg.vector(new double[]{0, 1, 2, 3, 4, 5}));
xTicks.setTickLabels(Arrays.asList("0", "1", "2", "3", "4", "5"));
plot.setXticks(xTicks);

AxisTicks yTicks = new AxisTicks();
yTicks.setTickValues(Linalg.vector(new double[]{0, 10, 20, 30, 40, 50}));
plot.setYticks(yTicks);
```

> **Caution**: `setXticks` / `setYticks` throw `UnsupportedOperationException`
> on the built-in SVG backend (the default provider used by `Plots.of(800, 600)`).
> Measured over 8 independent trials per method: 8/8 threw with
> `setXticks is not supported by the SVG backend` (0 successes, deterministic).
> Working alternative on SVG: encode the labels in `xlabel` / `ylabel`, or switch
> to the JavaFX / ECharts backends from `yishape-plot-ext` where `AxisTicks` is
> honored. Titles and axis labels (`setTitle` / `setXlabel` / `setYlabel`) do
> work on SVG.

### Axis Ticks Configuration

The `AxisTicks` class provides flexible axis tick configuration functionality:

```java
// Create tick configuration
AxisTicks ticks = new AxisTicks();

// Set tick values
ticks.setTickValues(Linalg.vector(new double[]{0, 25, 50, 75, 100}));

// Set tick labels
ticks.setTickLabels(Arrays.asList("0%", "25%", "50%", "75%", "100%"));

// Add single label
ticks.addTickLabel("Custom label"); // Custom label

// Check configuration
if (ticks.hasTickValues()) {
    System.out.println("Tick values set"); // Tick values have been set
}
if (ticks.hasTickLabels()) {
    System.out.println("Tick labels set"); // Tick labels have been set
}

// Apply to chart
plot.setXticks(ticks);
plot.setYticks(ticks);
```

### Exception Handling Configuration

```java
try {
    IPlot plot = Plots.of(800, 600);
    
    // Data validation
    if (x == null || y == null) {
        throw new PlotException("Data cannot be null"); // Data cannot be null
    }
    if (x.length() != y.length()) {
        throw new PlotException("X and Y vector lengths must match"); // X and Y vector lengths must be equal
    }
    
    // Create chart
    plot.line(x, y)
        .title("Data Chart") // Data chart
        .saveAsHtml("chart.html");
        
} catch (PlotException e) {
    System.err.println("Plotting exception: " + e.getMessage()); // Plotting exception
    // Handle plotting-related exceptions
} catch (Exception e) {
    System.err.println("Unknown exception: " + e.getMessage()); // Unknown exception
    // Handle other exceptions
}
```

### Advanced Configuration

`IPlot` does **not** expose `getTitle()` / `Legend` / direct access to the ECharts Java model —
prefer implementation-decoupled APIs such as **`title(...)`**, **`applyTheme`**, **`toJson`**.
If you need to reach into the ECharts `Option` object, do so in an extension wrapper around
`EchartsPlot` (not covered here).

## Output and Save

### Display Chart

```java
IPlot plot = Plots.of(800, 600);
// ... configure chart data ...
plot.show(); // Open chart in browser
```

### Save as HTML

```java
IPlot plot = Plots.of(800, 600);
// ... configure chart data ...
plot.saveAsHtml("chart.html"); // Save as HTML file
```

### Get HTML Content

```java
IPlot plot = Plots.of(800, 600);
// ... configure chart data ...
String html = plot.toHtml(); // Get HTML string
System.out.println(html);
```

### Get JSON Configuration

```java
IPlot plot = Plots.of(800, 600);
// ... configure chart data ...
String json = plot.toJson(); // Get JSON configuration
System.out.println(json);
```

---

## Style System

YiShape-Math implements a complete unified style system that provides matplotlib-like style control for all chart types and supports seaborn-style data grouping. This system completely eliminates code duplication through unified internal implementation, providing powerful and flexible plotting capabilities.

### Core Features

- **matplotlib-style style expressions** (e.g., "r-", "b--o", "g:^")
- **Complete style object system** (PlotStyle)
- **Rich palette management** (matplotlib, seaborn, echarts, etc.)
- **seaborn-style grouping display** (hue, style, size mapping)
- **Multi-dimensional data grouping** (grouping by color, line style, and markers simultaneously)
- **Intelligent theme management** (auto-recommendation, style fusion)

### Quick Start

#### Basic Style Expressions

```java
// Traditional way (still available)
plot.line(x, y);

// New style way - red solid line
plot.line(x, y, "r-");

// Single vector plotting (using index as X-axis)
plot.line(y, "b--");        // blue dashed line

// Blue dashed line with circle markers
plot.line(x, y, "b--o");

// Green dotted line with triangle markers
plot.line(x, y, "g:^");

// Black circle scatter
plot.scatter(x, y, "ko");

// Hexadecimal color
plot.line(x, y, "#FF5733-s");
```

#### PlotStyle Objects

```java
// Create custom style
PlotStyle style = new PlotStyle()
    .color("#FF6B6B")
    .lineStyle("dashed")
    .lineWidth(3.0)
    .marker("s")
    .markerSize(8.0)
    .alpha(0.8)
    .label("My Data");

// Apply style
plot.line(x, y, style);
plot.scatter(x, y, style);

// Factory methods
PlotStyle lineStyle = PlotStyle.line("#E74C3C", "solid", 2.5);
PlotStyle scatterStyle = PlotStyle.scatter("#3498DB", "o", 6.0);
```

#### Palette Support

> **Caution**: `setPalette`, `setDefaultStyle`, and `enableStyleSystem` throw
> `UnsupportedOperationException` on the built-in SVG backend. Measured over 8
> independent trials each (24 calls, 0 successes):
> `setPalette is not supported by the SVG backend` (and the analogous message
> for the other two). Working alternative that actually ran on SVG:
> `ColorPalette.getColor("matplotlib", 0)` + `new PlotStyle().color(c0)` --
> verified, wrote a 4719-byte SVG. `ColorPalette` itself is backend-independent;
> only the `IPlot.setPalette` switch is SVG-unsupported.

```java
// Set palette (JavaFX / ECharts backends only -- see caution above)
plot.setPalette("matplotlib");

// Use C0-C9 colors
plot.line(x, y, "C0-");  // matplotlib 0th color
plot.line(x, y, "C1--"); // matplotlib 1st color

// Switch to other palettes
plot.setPalette("seaborn");
plot.setPalette("echarts");
plot.setPalette("colorblind");
```

#### Seaborn-style Grouping Display

```java
// Group by color (automatically assign colors)
List<String> categories = Arrays.asList("A", "B", "A", "C", "B");
plot.line(x, y, categories);        // Each category automatically assigned different colors
plot.scatter(x, y, categories);     // Scatter plot also supports same grouping

// Multi-dimensional grouping (color + line style)
List<String> hue = Arrays.asList("Group1", "Group1", "Group2", "Group2");
List<String> lineStyle = Arrays.asList("solid", "dashed", "solid", "dashed");
plot.line(x, y, hue, lineStyle);   // Group by color and line style simultaneously
```

### Style Expression Syntax

#### Color Specifications

|Symbol |Color |Example |
|---------------|--------------|----------------|
| `r` |Red | `"r-"` |
| `g` |Green | `"g:"` |
| `b` |Blue | `"b--"` |
| `k` |Black | `"ko"` |
| `w` |White | `"w^"` |
| `y` |Yellow | `"y-"` |
| `c` |Cyan | `"c--"` |
| `m` |Magenta | `"ms"` |
| `C0-C9` |matplotlib colors | `"C0-"`, `"C1:"` |
| `#RRGGBB` |Hexadecimal | `"#FF5733-"` |

#### Line Styles

|Symbol |Style |Description |
|---------------|--------------|-------------------|
| `-` | solid |Solid line |
| `--` | dashed |Dashed line |
| `:` | dotted |Dotted line |
| `-.` | dashdot |Dash-dot line |

#### Marker Styles

|Symbol |Marker |Description |
|---------------|---------------|-------------------|
| `o` | circle |Circle |
| `s` | square |Square |
| `^` | triangle |Triangle |
| `v` | triangle |Downward triangle |
| `<` | triangle |Left triangle |
| `>` | triangle |Right triangle |
| `d` | diamond |Diamond |
| `*` | star |Star |
| `+` | plus |Plus |
| `x` | cross |Cross |
| `.` | point |Point |

### Palette System

[ColorPalette](../../src/main/java/com/yishape/lab/math/plot/ColorPalette.java) provides rich color management: multiple palettes, color operations, and accessibility-oriented helpers.

#### Built-in Palettes

| Name | Description | Color Count | Use Cases |
|-------------|-------------------|----------------------|-------------------|
| `matplotlib` | matplotlib default palette, scientific-computing standard | 10 | Scientific computing, data analysis |
| `echarts` | ECharts default palette, modern web style | 10 | Web apps, modern UIs |
| `seaborn` | Seaborn deep palette, statistical visualization | 10 | Statistical charts, data exploration |
| `muted` | Seaborn muted palette, soft tones | 10 | Academic reports, professional presentations |
| `pastel` | Seaborn pastel palette, gentle and light | 10 | Fresh designs, gentle presentations |
| `colorblind` | Color-blind friendly palette, accessible | 9 | Accessible design, general use |
| `blues` | Blue monochrome palette, professional | 9 | Business reports, professional presentations |
| `reds` | Red monochrome palette, alerting | 9 | Warning data, key metrics |
| `greens` | Green monochrome palette, natural | 9 | Environmental data, health metrics |

#### Palette Usage Examples

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.PlotStyle;
import java.util.Arrays;

// 1. Basic palette usage
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y1 = Linalg.vector(new double[]{10, 20, 15, 30, 25});
IVector<Double> y2 = Linalg.vector(new double[]{5, 15, 10, 25, 20});

Plots.of(800, 600)
    .setPalette("matplotlib")
    .line(x, y1, "C0-")
    .line(x, y2, "C1--")
    .title("matplotlib palette")
    .show();

String color = ColorPalette.getColor("echarts", 2);
String[] gradient = ColorPalette.generateAdvancedGradient(
        "#FF6B6B", "#4ECDC4", 5, "ease-in-out");
Plots.of(400, 300)
    .line(x, y1, new PlotStyle().color(gradient[2]).marker("o"))
    .title("Gradient color example")
    .show();
```

### Theme System

2D theme entry points: `Plots.of(..., "dark")`, `IPlot.theme(String)`, `IPlot.applyTheme(String)`.
To register a custom theme object use `ThemeManager.registerCustomTheme(String, ThemeManager.Theme)`
or its plot-level twin `Plots.registerTheme(String, ThemeManager.Theme)` — both take
**`ThemeManager.Theme`**. `IPlot` itself has **no** `registerTheme` (3D has
`I3dPlot.registerTheme(String, ThemeManager.Theme)`).
`IPlot.createGradientTheme(...)` / `IPlot.createMonochromeTheme(...)` take plain color strings.

Built-in theme name constants live in [`ThemeManager`](../../src/main/java/com/yishape/lab/math/plot/ThemeManager.java)
(`THEME_DEFAULT` … `THEME_COLORBLIND`). ECharts-side extras live in the optional
`yishape-plot-ext` class `EchartsThemeManager`; JavaFX-side in `JavaFxThemeManager`
(both in that optional JAR, not in this repository).

The table below lists the **`theme(String)` names actually recognized by `ThemeManager`**
(unknown names are ignored with a warning and the current theme is kept).

> **Caution**: earlier revisions of this page listed extra theme names (`blue`, `green`, `red`,
> `purple`, `orange`) that are **not** `ThemeManager` constants. Calling `theme("blue")` at HEAD
> keeps the current theme and logs a warning — it does not apply a blue theme. The working
> alternatives are the eleven names below, or `createMonochromeTheme` /
> `createGradientTheme` to build a custom one.

#### Built-in Themes

| Theme Name | Style | Use Cases | Background | Primary Colors |
|---------------------|-------------------------|-------------------|-------------------|----------------------|
| **default** | Classic default, balanced looks and readability | General purpose, most charts | White (#ffffff) | Classic ECharts blue-green |
| **light** | Bright and clean, daytime use | Reports, demos, everyday analysis | Pure white (#ffffff) | Soft blue-green |
| **dark** | Dark, eye-friendly, modern tech feel | Night use, tech showcases | Dark gray (#1e1e1e) | Bright blue-green |
| **academic** | Academic style, rigorous | Papers, research reports | Light gray (#fafafa) | Academic blue-green |
| **business** | Business style, modern and professional | Business reports, corporate decks | Light gray (#f8fafc) | Business blue-green |
| **minimal** | Minimalist, clean and clear | Minimal design, data display | Pure white (#ffffff) | Gray gradient |
| **rainbow** | Rainbow, lively and colorful | Creative showcases, art charts | Near-white (#fefefe) | Rainbow series |
| **vintage** | Vintage, warm and classic | Nostalgic themes, classic showcases | Beige (#f4f1de) | Warm vintage tones |
| **futuristic** | Futuristic, strong tech feel | Tech showcases, future themes | Deep blue-black (#0f0f23) | Neon color series |
| **seaborn** | Seaborn-style statistical palette | Statistical charts | Light | Seaborn deep colors |
| **colorblind** | Color-blind friendly | Accessible design | Light | Colorblind-safe series |

#### Theme Usage Examples

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;

IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
IVector<Double> sales = Linalg.vector(new double[]{100, 120, 110, 140, 130, 160, 150, 180, 170, 200});
IVector<Double> profit = Linalg.vector(new double[]{20, 25, 22, 30, 28, 35, 32, 40, 38, 45});

// Dark theme
Plots.of(800, 600, "dark").line(x, sales).title("Dark theme").xlabel("Month").ylabel("Sales").show();
Plots.of(800, 600, "academic").scatter(x, profit).title("Academic-style Profit Analysis").show();

// createGradientTheme is JavaFX / ECharts only -- see caution below
Plots.of()
        .createGradientTheme("sunset", "#FF6B6B", "#4ECDC4", "#F8F9FA")
        .theme("sunset")
        .line(x, sales)
        .title("Gradient-registered theme sunset")
        .show();

Plots.of(800, 600, "vintage")
        .line(x, sales, new PlotStyle().color("#FF6B6B").marker("o").lineWidth(2.5))
        .title("vintage + PlotStyle")
        .show();

for (String t : new String[] {"light", "dark", "academic", "business", "vintage", "futuristic"}) {
        Plots.of(400, 300, t).line(x, sales).title("Theme: " + t).show();
}
```

> **Caution**: `createGradientTheme` / `createMonochromeTheme` throw
> `UnsupportedOperationException` on the built-in SVG backend (8/8 trials each,
> deterministic). Working alternative that actually ran on SVG: a named theme via
> `Plots.of(400, 300, "dark").line(x, y).saveAsSvg(...)` (verified, wrote a
> 3831-byte SVG), or an explicit `PlotStyle().color(...)`.

## Performance Features

### Data Processing Capabilities

- **Large-scale Data Support**: Supports processing large amounts of data points
- **Memory Optimization**: Efficient data structure design
- **Rendering Performance**: JavaFX and ECharts take different rendering paths; 3D ECharts GL uses WebGL

### Interactive Features

- **Zoom and Pan**: Supports zoom and pan operations on charts
- **Data Point Hover**: Mouse hover displays detailed information
- **Legend Interaction**: Click legend to show/hide data series
- **Tooltip**: Rich tooltip information

### Themes and Styles

- **Built-in Themes**: Supports multiple built-in themes
- **Custom Styles**: Supports custom colors, fonts and other styles
- **Responsive Design**: Supports adaptation to different screen sizes

## Best Practices

### Data Preparation

```java
// Ensure data quality
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5});
if (data.length() == 0) {
    throw new IllegalArgumentException("Data cannot be empty"); // Data cannot be empty
}

// Handle missing values
for (int i = 0; i < data.length(); i++) {
    if (Double.isNaN(data.get(i))) {
        data.set(i, 0.0); // Replace NaN values with 0
    }
}
```

### Chart Selection

```java
// Choose appropriate chart based on data type
if (isTimeSeriesData(data)) {
    plot.line(x, y); // Use line chart for time series data
} else if (isCategoricalData(data)) {
    plot.bar(data); // Use bar chart for categorical data
} else if (isDistributionData(data)) {
    plot.hist(data, true); // Use histogram for distribution data
}
```

### Performance Optimization

```java
// For large datasets, consider data downsampling
if (data.length() > 10000) {
    // IVector has no sample(); strided slice keeps ~1000 evenly spaced points
    data = data.slice(0, data.length(), Math.max(1, data.length() / 1000));
}

// Use appropriate data structures
IVector<Double> optimizedData = data.copy(); // Avoid unnecessary data copying
```

### Error Handling

```java
try {
    IPlot plot = Plots.of(800, 600);
    plot.line(x, y);
    plot.saveAsHtml("chart.html");
} catch (Exception e) {
    System.err.println("Error creating chart: " + e.getMessage()); // Error creating chart
    // Handle error cases
}
```

## Notes

1. **ECharts Dependency**: Ensure the project includes yishape-plot-ext dependency
2. **Browser Compatibility**: Generated HTML files require modern browser support
3. **Data Format**: Ensure input data format is correct, avoid null or invalid values
4. **Memory Usage**: For large datasets, pay attention to memory usage
5. **File Permissions**: Ensure sufficient file write permissions

## Extensibility

The visualization package is designed to support extensions:

- **New Chart Types**: New chart types can be easily added
- **Custom Themes**: Supports custom themes and styles
- **Plugin System**: Supports plugin extension functionality
- **Export Formats**: Supports more export formats (PNG, SVG, etc.)

## Application Scenarios

### Data Analysis

- Exploratory data analysis
- Statistical chart generation
- Data distribution visualization
- Violin plot analysis
- Box plot statistics

### Scientific Computing

- Function plotting
- Experimental result visualization
- Numerical computation display

### Business Intelligence

- Dashboard creation
- Business metrics monitoring
- Report chart generation

### Machine Learning

- Model performance visualization
- Feature importance display
- Training process monitoring
- Data distribution analysis
- Model comparison evaluation

---

**Data Visualization** - Let data speak, make insights clearer!

## Examples

More complete, runnable examples live in
[Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md).

## See Also

- [Vector-Operations.md](Vector-Operations.md) -- `IVector` data consumed by `Plots` series methods
- [Matrix-Operations.md](Matrix-Operations.md) -- `IMatrix` inputs for heatmaps and grids
- [Statistics-Operations.md](Statistics-Operations.md) -- distributions behind histograms, box, and violin plots
- [Signal-Processing.md](Signal-Processing.md) -- time-series signals often rendered with `Plots.line`
