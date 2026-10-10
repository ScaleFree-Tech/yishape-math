# Data Visualization Examples

**English** | [简体中文](../../zh/examples/Visualization-Plotting-Examples.md)

## Overview

This document systematically organizes detailed usage examples for the `Plots` data visualization facade in order from simple to complex; each level includes corresponding theoretical background, practical examples, and advanced guidance.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Part 1: Getting Started](#part-1-getting-started)
- [Part 2: Basic Applications](#part-2-basic-applications)
- [Part 3: Intermediate Applications](#part-3-intermediate-applications)
- [Part 4: Advanced Applications](#part-4-advanced-applications)
- [Part 5: Professional Applications](#part-5-professional-applications)
- [Advanced Configuration and Customization](#advanced-configuration-and-customization)
- [Error Handling and Performance Optimization](#error-handling-and-performance-optimization)
- [Part 6: Style System](#part-6-style-system)
- [Part 7: Advanced Application Scenarios](#part-7-advanced-application-scenarios)
- [Part 8: Extended 2D Charts](#part-8-extended-2d-charts)
- [Part 9: 3D Data Visualization](#part-9-3d-data-visualization)
- [Summary](#summary)
- [Learning Path Recommendations](#learning-path-recommendations)
- [See Also](#see-also)

> The appendix **Extended 2D / 3D** subsections used to be mislabeled as Parts 4 and 5; they have been renamed Parts 8 and 9 so they no longer collide with the main text.

---

## Quick Start

The smallest complete example — a 5-point line chart written to SVG (no display required):

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class PlottingQuickStart {
    public static void main(String[] args) {
        // 5-point demo series
        double[] data = {1, 2, 3, 4, 5};
        IVector<Double> y = Linalg.vector(data);

        // Smallest complete chart: line + title, exported to SVG
        Plots.of(800, 600)
            .line(y)
            .title("My first chart")
            .saveAsSvg("first_chart.svg");
    }
}
```

`Plots.of(width, height)` builds a 2D chart on the built-in SVG backend. Chain chart methods (`line`, `scatter`, `bar`, ...), then set `title` / `xlabel` / `ylabel`. Finish with `saveAsSvg(path)` or `saveAsPng(path)`; `.show()` opens an interactive window and needs a display.

---

## Part 1: Getting Started

### Environment Setup and Basic Concepts

#### Create Your First Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class FirstChartExample {
    public static void main(String[] args) {
        // Generate simple data
        double[] data = {1, 2, 3, 4, 5};
        IVector<Double> y = Linalg.vector(data);
        
        // Create chart using the fluent API
        Plots.of(800, 600)
            .line(y)
            .title("My first chart")
            .show();
    }
}
```

### Single Vector Line Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class SingleVectorLineExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // Create line chart using the fluent API
        Plots.of(800, 600)
            .line(y)
            .title("Sales trend")
            .xlabel("Time (month)")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

### Basic Scatter Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BasicScatterExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // Create scatter chart using the fluent API
        Plots.of(800, 600)
            .scatter(x, y)
            .title("Height vs weight")
            .xlabel("Height (cm)")
            .ylabel("Weight (kg)")
            .show();
    }
}
```

### Style System Examples

#### Basic Style Expressions

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BasicStyleExpressionExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // Create chart using a style string
        Plots.of(800, 600)
            .line(x, y, "r-")  // Red solid line
            .title("Style expression example")
            .show();
        
        // Scatter style
        Plots.of(800, 600)
            .scatter(x, y, "ko")  // Black circles
            .title("Scatter style example")
            .show();
    }
}
```

#### PlotStyle Object Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class PlotStyleExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // Create custom style
        PlotStyle style = new PlotStyle()
            .color("#FF6B6B")
            .lineStyle("dashed")
            .lineWidth(3.0)
            .marker("s")
            .markerSize(8.0)
            .alpha(0.8)
            .label("My data");
        
        // Apply style
        Plots.of(800, 600)
            .line(x, y, style)
            .title("PlotStyle object example")
            .show();
    }
}
```

#### Palette Examples

> **Caution**: the SVG backend does not support `setPalette` (measured at HEAD). The working alternative below reads palette colors explicitly via `ColorPalette.getPalette("matplotlib")` and passes them as `PlotStyle` colors — compiled (`javac` exit 0) and run (`java` exit 0). Measured stdout: `Palette size: 10, C0: #1f77b4, C1: #ff7f0e`.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class PaletteExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y1 = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        IVector<Double> y2 = Linalg.vector(new double[]{15, 25, 20, 35, 30});

        // Working alternative to setPalette (SVG backend does not support setPalette):
        // read palette colors explicitly via ColorPalette and pass them as PlotStyle
        String[] palette = ColorPalette.getPalette("matplotlib");
        System.out.println("Palette size: " + palette.length + ", C0: " + palette[0] + ", C1: " + palette[1]);

        IPlot plot = Plots.of(800, 600);
        plot.line(x, y1, new PlotStyle().color(palette[0]).lineStyle("solid"));
        plot.line(x, y2, new PlotStyle().color(palette[1]).lineStyle("dashed"));

        plot.title("Palette example (explicit colors)")
            .show();
    }
}
```

#### Grouping Display Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class GroupingExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> categories = Arrays.asList("A", "A", "A", "A", "A", "B", "B", "B", "B", "B");
        
        // Group by color (auto-assigned colors)
        Plots.of(800, 600)
            .line(x, y, categories)
            .title("Grouping example")
            .show();
        
        // Multi-dimensional grouping (color + line style)
        List<String> hue = Arrays.asList("Group1", "Group1", "Group2", "Group2", "Group1", "Group1", "Group2", "Group2", "Group1", "Group1");
        List<String> lineStyle = Arrays.asList("solid", "solid", "dashed", "dashed", "solid", "solid", "dashed", "dashed", "solid", "solid");
        
        Plots.of(800, 600)
            .line(x, y, hue, lineStyle)
            .title("Multi-dimensional grouping example")
            .show();
    }
}
```

#### Style System Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class StyleSystemExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // Build a PlotStyle with color, line, marker and alpha
        PlotStyle advancedStyle = new PlotStyle()
            .color("#3498DB")
            .lineStyle("solid")
            .lineWidth(2.5)
            .marker("o")
            .markerSize(6.0)
            .alpha(0.9);

        // Extra properties can be attached via setProperty
        advancedStyle.setProperty("emphasisColor", "#E74C3C");
        advancedStyle.setProperty("blurAlpha", 0.3);

        // Apply style
        Plots.of(800, 600)
            .line(x, y, advancedStyle)
            .title("Style system example", "Color, line, marker and alpha")
            .xlabel("X")
            .ylabel("Y")
            .show();
    }
}
```

#### Intelligent Color Operations Example

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class IntelligentColorExample {
    public static void main(String[] args) {
        // Multi-series sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        List<IVector<Double>> dataSeries = Arrays.asList(
            Linalg.vector(new double[]{10, 20, 15, 30, 25}),
            Linalg.vector(new double[]{15, 25, 20, 35, 30}),
            Linalg.vector(new double[]{8, 18, 12, 28, 22}),
            Linalg.vector(new double[]{12, 22, 17, 32, 27})
        );

        // Build a harmonious color ramp via ColorPalette gradient generation
        String[] colorSeries = ColorPalette.generateAdvancedGradient(
            "#3498DB", "#E74C3C", dataSeries.size(), "linear");

        // Create multi-series chart
        IPlot plot = Plots.of(800, 600);
        for (int i = 0; i < dataSeries.size(); i++) {
            PlotStyle seriesStyle = new PlotStyle()
                .color(colorSeries[i])
                .lineWidth(2.0)
                .marker("o")
                .markerSize(5.0)
                .label("Series " + (i + 1));

            plot.line(x, dataSeries.get(i), seriesStyle);
        }

        plot.title("Intelligent color series", "Linear gradient from ColorPalette")
            .xlabel("Time")
            .ylabel("Value")
            .show();
    }
}
```

#### Theme Application Example

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.ThemeManager;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public class ThemeApplicationExample {
    public static void main(String[] args) {
        // Generate sample OHLC financial data
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [open, close, low, high]
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> ohlcData = Linalg.matrix(ohlcArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");

        // Choose a built-in theme constant (real API)
        String recommendedTheme = ThemeManager.THEME_BUSINESS;
        Map<String, Object> config = ThemeManager.getBuiltinTheme(recommendedTheme);
        System.out.println("Theme keys: " + config.keySet());

        // Create themed candlestick chart
        Plots.of(1000, 600, recommendedTheme)
            .candlestick(ohlcData, dates)
            .title("Themed candlestick", "Business theme")
            .xlabel("Date")
            .ylabel("Price (USD)")
            .show();

        // Custom style using colors from the theme palette
        ThemeManager manager = new ThemeManager(recommendedTheme);
        String[] palette = manager.getColorPalette();
        PlotStyle customStyle = new PlotStyle()
            .color(palette.length > 0 ? palette[0] : "#FF6B6B")
            .lineWidth(2.0);

        // Apply the styled series under the same theme
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        Plots.of(800, 600, recommendedTheme)
            .line(x, y, customStyle)
            .title("Theme palette style")
            .show();
    }
}
```

---

## Part 2: Basic Applications

### Two Vector Line Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class TwoVectorLineExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // Create two-vector line chart using the fluent API
        Plots.of(800, 600)
            .line(x, y)
            .title("Sales trend", "Monthly sales 2024")
            .xlabel("Month")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

### Multi-group Scatter Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupScatterExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> hue = Arrays.asList("Product A", "Product A", "Product A", "Product A", "Product A",
                                        "Product B", "Product B", "Product B", "Product B", "Product B");
        
        // Create multi-group scatter chart using the fluent API
        Plots.of(800, 600)
            .scatter(x, y, hue)
            .title("Product comparison", "Monthly product sales 2024")
            .xlabel("Month")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

### Pie Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class PieChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{30, 25, 20, 15, 10});
        
        // Create pie chart using the fluent API
        Plots.of(600, 600)
            .pie(data)
            .title("Market share distribution", "Product line market share 2024")
            .show();
    }
}
```

### Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BarChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // Create bar chart using the fluent API
        Plots.of(800, 600)
            .bar(data)
            .title("Sales performance comparison", "Quarterly sales 2024")
            .xlabel("Quarter")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

---

## Part 3: Intermediate Applications

### Grouped Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class GroupedBarChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> hue = Arrays.asList("Group A", "Group B", "Group A", "Group B", "Group A");
        
        // Create grouped bar chart using the fluent API
        Plots.of(800, 600)
            .bar(data, hue)
            .title("Grouped bar chart", "Compare data across groups")
            .xlabel("Category")
            .ylabel("Value")
            .show();
    }
}
```

### Multi-group Line Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupLineChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> hue = Arrays.asList("Product A", "Product A", "Product A", "Product A", "Product A",
                                        "Product B", "Product B", "Product B", "Product B", "Product B");
        
        // Create multi-group line chart using the fluent API
        Plots.of(800, 600)
            .line(x, y, hue)
            .title("Product comparison", "Monthly product sales 2024")
            .xlabel("Month")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

### Histogram

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;

public class HistogramExample {
    public static void main(String[] args) {
        // Generate sample data
        double[] histData = new double[100];
        for (int i = 0; i < 100; i++) {
            histData[i] = (double) (Math.random() * 10 + 5); // Mean 10, standard deviation about 2.9
        }
        IVector<Double> histVector = IVector.of(histData);
        
        // Create histogram (with fit line) using the fluent API
        Plots.of(800, 600)
            .hist(histVector, true)
            .title("Data distribution histogram", "Normal fit of sample data")
            .xlabel("Value bin")
            .ylabel("Frequency")
            .show();
    }
}
```

### Box Plot

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class BoxPlotExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        List<String> labels = Arrays.asList("Dataset");
        
        // Create box plot using the fluent API
        Plots.of(800, 600)
            .boxplot(data, labels)
            .title("Data distribution box plot", "Distribution per metric")
            .xlabel("Metric")
            .ylabel("Value")
            .show();
    }
}
```

### Violin Plot

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ViolinPlotExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        
        // Create violin plot using the fluent API
        Plots.of(800, 600)
            .violinplot(data)
            .title("Data distribution violin plot", "Distribution shape and statistics")
            .xlabel("Value")
            .ylabel("Density")
            .show();
    }
}
```

### Multi-group Violin Plot

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupViolinPlotExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                             2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
        List<String> labels = Arrays.asList("Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A", "Group A",
                                           "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B", "Group B");
        
        // Create multi-group violin plot using the fluent API
        Plots.of(800, 600)
            .violinplot(data, labels)
            .title("Multi-group distribution comparison", "Distribution comparison across groups")
            .xlabel("Group")
            .ylabel("Density")
            .show();
    }
}
```

---

## Part 4: Advanced Applications

### Polar Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarBarChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E");
        
        // Create polar bar chart using the fluent API
        Plots.of(600, 600)
            .polarBar(data, categories)
            .title("Polar bar chart")
            .show();
    }
}
```

### Polar Line Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarLineChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E");
        
        // Create polar line chart using the fluent API
        Plots.of(600, 600)
            .polarLine(data, categories)
            .title("Polar line chart")
            .show();
    }
}
```

### Polar Scatter Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarScatterChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("Category A", "Category B", "Category C", "Category D", "Category E");
        
        // Create polar scatter chart using the fluent API
        Plots.of(600, 600)
            .polarScatter(data, categories)
            .title("Polar scatter chart")
            .show();
    }
}
```

### Heatmap

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class HeatmapExample {
    public static void main(String[] args) {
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
        
        // Create heatmap using the fluent API
        Plots.of(800, 600)
            .heatmap(data, xLabels, yLabels)
            .title("Correlation heatmap", "Correlation between metrics")
            .show();
    }
}
```

### Radar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class RadarChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{80, 90, 70, 85, 95, 75});
        List<String> indicators = Arrays.asList("Metric 1", "Metric 2", "Metric 3", "Metric 4", "Metric 5", "Metric 6");
        
        // Create radar chart using the fluent API
        Plots.of(600, 600)
            .radar(data, indicators)
            .title("Skill radar chart", "Skill assessment")
            .show();
    }
}
```

### Violin Plot Fluent API

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ViolinPlotFluentAPIExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        
        // Create violin plot using the fluent API
        Plots.of(800, 600)
            .violinplot(data)
            .title("Data distribution analysis", "Violin plot of distribution features")
            .xlabel("Value")
            .ylabel("Density")
            .show();
    }
}
```

### Candlestick Chart

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class CandlestickChartExample {
    public static void main(String[] args) {
        // Generate sample data (open, close, low, high)
        double[][] candlestickArray = {
            {100, 110, 95, 115},
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> candlestickData = Linalg.matrix(candlestickArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");
        
        // Create candlestick chart using the fluent API
        Plots.of(1000, 600)
            .candlestick(candlestickData, dates)
            .title("Stock price candlestick", "Stock price Jan 2024")
            .xlabel("Date")
            .ylabel("Price (USD)")
            .show();
    }
}
```

---

## Part 5: Professional Applications

### Funnel Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class FunnelChartExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> data = Linalg.vector(new double[]{100, 80, 60, 40, 20});
        List<String> labels = Arrays.asList("Visit", "Sign up", "Purchase", "Payment", "Complete");
        
        // Create funnel chart using the fluent API
        Plots.of(800, 600)
            .funnel(data, labels)
            .title("User conversion funnel", "Conversion from visit to purchase")
            .show();
    }
}
```

### Sankey Chart

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SankeyChartExample {
    public static void main(String[] args) {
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
        
        // Create sankey chart using the fluent API
        Plots.of(1000, 600)
            .sankey(nodes, links)
            .title("Data flow diagram", "Data flow between systems")
            .show();
    }
    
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
}
```

### Sunburst Chart

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SunburstChartExample {
    public static void main(String[] args) {
        // Create hierarchical data
        List<Map<String, Object>> sunburstData = new ArrayList<>();
        sunburstData.add(createSunburstNode("root", "Root node", 100));
        sunburstData.add(createSunburstNode("child1", "Child 1", 60, "root"));
        sunburstData.add(createSunburstNode("child2", "Child 2", 40, "root"));
        sunburstData.add(createSunburstNode("grandchild1", "Grandchild 1", 30, "child1"));
        sunburstData.add(createSunburstNode("grandchild2", "Grandchild 2", 30, "child1"));
        
        // Create sunburst chart using the fluent API
        Plots.of(800, 800)
            .sunburst(sunburstData)
            .title("Organization chart", "Headcount by department")
            .show();
    }
    
    private static Map<String, Object> createSunburstNode(String id, String name, int value) {
        Map<String, Object> node = new HashMap<>();
        node.put("id", id);
        node.put("name", name);
        node.put("value", value);
        return node;
    }
    
    private static Map<String, Object> createSunburstNode(String id, String name, int value, String parent) {
        Map<String, Object> node = createSunburstNode(id, name, value);
        node.put("parent", parent);
        return node;
    }
}
```

### Theme River Chart

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class ThemeRiverChartExample {
    public static void main(String[] args) {
        // Create time series data
        List<Map<String, Object>> themeRiverData = new ArrayList<>();
        themeRiverData.add(createThemeRiverNode("2024-01-01", "Category A", 10));
        themeRiverData.add(createThemeRiverNode("2024-01-01", "Category B", 20));
        themeRiverData.add(createThemeRiverNode("2024-01-02", "Category A", 15));
        themeRiverData.add(createThemeRiverNode("2024-01-02", "Category B", 25));
        
        List<String> categories = Arrays.asList("Category A", "Category B");
        
        // Create theme river chart using the fluent API
        Plots.of(1200, 600)
            .themeRiver(themeRiverData, categories)
            .title("News heat trend", "Heat change per topic")
            .show();
    }
    
    private static Map<String, Object> createThemeRiverNode(String time, String category, int value) {
        Map<String, Object> node = new HashMap<>();
        node.put("time", time);
        node.put("category", category);
        node.put("value", value);
        return node;
    }
}
```

### Graph Chart

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class GraphChartExample {
    public static void main(String[] args) {
        // Create node data
        List<Map<String, Object>> nodes = new ArrayList<>();
        nodes.add(createGraphNode("node1", "Node 1"));
        nodes.add(createGraphNode("node2", "Node 2"));
        nodes.add(createGraphNode("node3", "Node 3"));
        
        // Create link data
        List<Map<String, Object>> links = new ArrayList<>();
        links.add(createGraphLink("node1", "node2", 10));
        links.add(createGraphLink("node2", "node3", 15));
        links.add(createGraphLink("node1", "node3", 20));
        
        // Create graph chart using the fluent API
        Plots.of(1000, 800)
            .graph(nodes, links)
            .title("Social network graph", "User relationship network")
            .show();
    }
    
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
}
```

### Parallel Coordinates Chart

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class ParallelCoordinatesChartExample {
    public static void main(String[] args) {
        // Create data matrix
        double[][] dataArray = {
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            {3, 4, 5, 6},
            {4, 5, 6, 7}
        };
        IMatrix<Double> data = Linalg.matrix(dataArray);
        List<String> dimensions = Arrays.asList("Dim 1", "Dim 2", "Dim 3", "Dim 4");
        
        // Create parallel coordinates chart using the fluent API
        Plots.of(1200, 600)
            .parallel(data, dimensions)
            .title("Multi-dimensional data distribution", "Distribution per dimension")
            .show();
    }
}
```

### Gauge Chart

```java
import com.yishape.lab.math.plot.Plots;

public class GaugeChartExample {
    public static void main(String[] args) {
        // Set parameters
        double value = 75.5f;
        double max = 100.0f;
        double min = 0.0f;
        
        // Create gauge chart using the fluent API
        Plots.of(400, 400)
            .gauge(value, max, min)
            .title("System performance monitor", "Real-time CPU usage")
            .show();
    }
}
```

### Comprehensive Violin Plot Analysis

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class ComprehensiveViolinAnalysisExample {
    public static void main(String[] args) {
        // Generate multi-group comparison data
        double[] groupA = new double[50];
        double[] groupB = new double[50];
        double[] groupC = new double[50];
        
        // Generate data with different distributions
        for (int i = 0; i < 50; i++) {
            groupA[i] = (double) (Math.random() * 10 + 5); // Normal distribution
            groupB[i] = (double) (Math.random() * 15 + 10); // Right-skewed distribution
            groupC[i] = (double) (Math.random() * 8 + 8); // Left-skewed distribution
        }
        
        // Merge data
        double[] allData = new double[150];
        String[] allLabels = new String[150];
        
        System.arraycopy(groupA, 0, allData, 0, 50);
        System.arraycopy(groupB, 0, allData, 50, 50);
        System.arraycopy(groupC, 0, allData, 100, 50);
        
        Arrays.fill(allLabels, 0, 50, "Group A");
        Arrays.fill(allLabels, 50, 100, "Group B");
        Arrays.fill(allLabels, 100, 150, "Group C");
        
        IVector<Double> data = IVector.of(allData);
        List<String> labels = Arrays.asList(allLabels);
        
        // Create multi-group violin plot using the fluent API
        Plots.of(1000, 600)
            .violinplot(data, labels)
            .title("Multi-group distribution analysis", "Distribution features by group")
            .xlabel("Group")
            .ylabel("Value density")
            .show();
    }
}
```

### Tree Chart Example

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class TreeChartExample {
    public static void main(String[] args) {
        // Create tree data
        List<Map<String, Object>> treeData = new ArrayList<>();
        treeData.add(createTreeNode("root", "Root node", 100));
        treeData.add(createTreeNode("child1", "Child 1", 60, "root"));
        treeData.add(createTreeNode("child2", "Child 2", 40, "root"));
        treeData.add(createTreeNode("grandchild1", "Grandchild 1", 30, "child1"));
        treeData.add(createTreeNode("grandchild2", "Grandchild 2", 30, "child1"));
        treeData.add(createTreeNode("grandchild3", "Grandchild 3", 20, "child2"));
        treeData.add(createTreeNode("grandchild4", "Grandchild 4", 20, "child2"));
        
        // Create tree chart using the fluent API
        Plots.of(1000, 800)
            .tree(treeData)
            .title("Organization chart", "Headcount by department")
            .show();
    }
    
    private static Map<String, Object> createTreeNode(String id, String name, int value) {
        Map<String, Object> node = new HashMap<>();
        node.put("id", id);
        node.put("name", name);
        node.put("value", value);
        return node;
    }
    
    private static Map<String, Object> createTreeNode(String id, String name, int value, String parent) {
        Map<String, Object> node = createTreeNode(id, name, value);
        node.put("parent", parent);
        return node;
    }
}
```

### Treemap Chart Example

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class TreemapChartExample {
    public static void main(String[] args) {
        // Create hierarchical data
        List<Map<String, Object>> treemapData = new ArrayList<>();
        treemapData.add(createTreemapNode("root", "Total sales", 1000));
        treemapData.add(createTreemapNode("region1", "North region", 400, "root"));
        treemapData.add(createTreemapNode("region2", "East region", 350, "root"));
        treemapData.add(createTreemapNode("region3", "South region", 250, "root"));
        treemapData.add(createTreemapNode("product1", "Product A", 200, "region1"));
        treemapData.add(createTreemapNode("product2", "Product B", 200, "region1"));
        treemapData.add(createTreemapNode("product3", "Product C", 180, "region2"));
        treemapData.add(createTreemapNode("product4", "Product D", 170, "region2"));
        treemapData.add(createTreemapNode("product5", "Product E", 120, "region3"));
        treemapData.add(createTreemapNode("product6", "Product F", 130, "region3"));
        
        // Create treemap chart using the fluent API
        Plots.of(800, 600)
            .treemap(treemapData)
            .title("Sales treemap", "Product sales by region")
            .show();
    }
    
    private static Map<String, Object> createTreemapNode(String id, String name, int value) {
        Map<String, Object> node = new HashMap<>();
        node.put("id", id);
        node.put("name", name);
        node.put("value", value);
        return node;
    }
    
    private static Map<String, Object> createTreemapNode(String id, String name, int value, String parent) {
        Map<String, Object> node = createTreemapNode(id, name, value);
        node.put("parent", parent);
        return node;
    }
}
```

---

## Advanced Configuration and Customization

### Custom Theme

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class CustomThemeExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // Create chart with custom theme using the fluent API
        Plots.of(800, 600, "dark")
            .line(x, y)
            .title("Custom theme chart", "Using dark theme")
            .xlabel("X axis")
            .ylabel("Y axis")
            .show();
    }
}
```

### Custom Axis

> **Caution**: the default SVG backend throws `UnsupportedOperationException` on `setXticks` / `setYticks` (measured at HEAD). The working alternative below uses the category-tick `bar(List<String>, IVector)` overload, which accepts label strings directly — compiled (`javac` exit 0) and run (`java` exit 0).

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class CustomAxisExample {
    public static void main(String[] args) {
        // Generate sample data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // Working alternative to AxisTicks + setXticks (SVG backend throws
        // UnsupportedOperationException for setXticks/setYticks): use the
        // category-tick bar overload that accepts label strings directly
        List<String> months = Arrays.asList("Jan", "Feb", "Mar", "Apr", "May");

        Plots.of(800, 600)
            .bar(months, y)
            .title("Custom axis labels (category ticks)")
            .xlabel("Month")
            .ylabel("Sales (10k USD)")
            .show();
    }
}
```

---

## Error Handling and Performance Optimization

### Data Validation

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class DataValidationExample {
    public static void main(String[] args) {
        try {
            // Check whether data is empty
            IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5});
            if (data.length() == 0) {
                throw new IllegalArgumentException("Data must not be empty");
            }
            
            // Draw chart using the fluent API
            Plots.of(800, 600)
                .line(data)
                .show();
            
        } catch (IllegalArgumentException e) {
            System.err.println("Data validation error: " + e.getMessage());
        } catch (Exception e) {
            System.err.println("Error creating chart: " + e.getMessage());
        }
    }
}
```

### Large Dataset Processing

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;

public class LargeDatasetExample {
    public static void main(String[] args) {
        // Generate large dataset
        double[] dataArray = new double[10000];
        for (int i = 0; i < 10000; i++) {
            dataArray[i] = (double) Math.sin(i * 0.01) * 100 + (double) Math.random() * 10;
        }
        IVector<Double> data = IVector.of(dataArray);
        
        // For large datasets, consider data sampling
        if (data.length() > 1000) {
            System.out.println("Large dataset, sampling recommended");
        }
        
        // Draw chart using the fluent API
        Plots.of(1200, 800)
            .line(data)
            .title("Large dataset example", "Contains 10000 data points")
            .xlabel("Index")
            .ylabel("Value")
            .show();
    }
}
```

---

## Part 6: Style System

### Style Expression Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class StyleExpressionExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // Basic style expressions
        Plots.of(800, 600)
            .line(x, y, "r-")  // Red solid line
            .title("Red solid line")
            .show();
            
        Plots.of(800, 600)
            .line(x, y, "b--o")  // Blue dashed line with circles
            .title("Blue dashed with circles")
            .show();
            
        Plots.of(800, 600)
            .scatter(x, y, "ko")  // Black circle scatter
            .title("Black circle scatter")
            .show();
            
        // Hex color
        Plots.of(800, 600)
            .line(x, y, "#FF5733-s")  // Hex color with square marker
            .title("Hex color square marker")
            .show();
            
        // C0-C9 colors (matplotlib style)
        Plots.of(800, 600)
            .line(x, y, "C0-")  // matplotlib color 0
            .title("matplotlib C0 color")
            .show();
    }
}
```

### Style Converter Advanced Color Operations

> **Caution**: `StyleConverter` does not exist in the library (measured: 0 symbol hits at HEAD). The `ColorPalette` gradient / contrast / parse / contrast-color calls below are the working replacement — compiled (`javac` exit 0) and run (`java` exit 0). Measured stdout: `Color contrast: 6.85780607709786`, `Base color RGB: 52, 152, 219`, `Contrast color on base: #000000`.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class StyleConverterExample {
    public static void main(String[] args) {
        String baseColor = "#3498DB";

        // Linear multi-step gradient (ColorPalette.generateAdvancedGradient)
        String[] gradient = ColorPalette.generateAdvancedGradient(
            "#FF6B6B", "#4ECDC4", 5, "linear");

        // Color contrast ratio, always >= 1 — higher means stronger contrast
        double contrast = ColorPalette.calculateColorContrast("#FF6B6B", "#4ECDC4");
        System.out.println("Color contrast: " + contrast);

        // Parse a named/hex color to RGB components
        int[] rgb = ColorPalette.parseColorToRGB(baseColor);
        System.out.println("Base color RGB: " + rgb[0] + ", " + rgb[1] + ", " + rgb[2]);

        // Pick a readable foreground for the base color
        String onBase = ColorPalette.getContrastColor(baseColor);
        System.out.println("Contrast color on base: " + onBase);

        // Apply the gradient to multi-series data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IPlot plot = Plots.of(800, 600);

        for (int i = 0; i < gradient.length; i++) {
            IVector<Double> y = Linalg.vector(new double[]{
                10 + i * 5, 20 + i * 3, 15 + i * 4, 30 + i * 2, 25 + i * 6
            });
            PlotStyle style = new PlotStyle().color(gradient[i]).lineWidth(2.0);
            plot.line(x, y, style);
        }

        plot.title("Linear gradient series").show();
    }
}
```

### Seaborn Style Mapper Grouping Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.SeabornStyleMapper;
import java.util.Arrays;
import java.util.List;

public class SeabornStyleMapperExample {
    public static void main(String[] args) {
        // Create mapper with palette / style / marker sequences
        SeabornStyleMapper mapper = new SeabornStyleMapper()
            .setHuePalette("viridis")
            .setStyleSequence(new String[]{"solid", "dashed", "dotted"})
            .setMarkerSequence(new String[]{"o", "s", "^", "v"});

        // Group labels (one per data point)
        List<String> groups = Arrays.asList(
            "GroupA", "GroupA", "GroupA", "GroupA", "GroupA",
            "GroupB", "GroupB", "GroupB", "GroupB", "GroupB");

        // Real API: createMapping(...) then createStyle(mapping, hueValue, ...)
        SeabornStyleMapper.GroupStyleMapping mapping =
            mapper.createMapping(groups, null, null, null);
        PlotStyle styleA = mapper.createStyle(mapping, "GroupA", null, null, null);
        PlotStyle styleB = mapper.createStyle(mapping, "GroupB", null, null, null);

        // Create grouped chart — one line per group
        IVector<Double> xA = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> yA = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        IVector<Double> xB = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> yB = Linalg.vector(new double[]{15, 25, 20, 35, 30});

        IPlot plot = Plots.of(800, 600);
        plot.line(xA, yA, styleA);
        plot.line(xB, yB, styleB);

        plot.title("Seaborn-style grouped lines").show();
    }
}
```

### Universal Style Applier Examples

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class UniversalStyleApplierExample {
    public static void main(String[] args) {
        // Create a reusable style (color, width, alpha)
        PlotStyle universalStyle = new PlotStyle()
            .color("#3498DB")
            .lineWidth(2.5)
            .alpha(0.8);

        // Apply to different chart types
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // Same style instance works for line, scatter and bar
        Plots.of(800, 600).line(x, y, universalStyle).title("Universal style line").show();
        Plots.of(800, 600).scatter(x, y, universalStyle).title("Universal style scatter").show();
        Plots.of(800, 600).bar(y, universalStyle).title("Universal style bar").show();
    }
}
```

### Theme Manager Examples

> **Caution**: `ThemeManager.recommendTheme(String, String, String)` and `ThemeManager.applyThemeToStyle(PlotStyle, String)` do **not** exist at HEAD. An earlier draft of this example called both; `javac` rejects them with `cannot find symbol` (measured 2026-10-07, 2/2 dead call shapes). Use the real API instead — `ThemeManager.getBuiltinThemeNames()`, `ThemeManager.getBuiltinTheme(String)`, `ThemeManager.createGradientTheme(...)` + `ThemeManager.registerCustomTheme(...)`, and the instance methods `setTheme` / `getCurrentConfig` / `getColorPalette`. The example below was compiled (`javac` exit 0) and run (`java` exit 0); measured stdout: `Built-in themes: [default, light, dark, academic, business, minimal, rainbow, vintage, futuristic, seaborn, colorblind]`, `Current theme: seaborn`, `Palette size: 10, first: #4878d0`.

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.ThemeManager;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

public class ThemeManagerExample {
    public static void main(String[] args) {
        // List built-in theme names (real API: ThemeManager.getBuiltinThemeNames)
        List<String> builtin = ThemeManager.getBuiltinThemeNames();
        System.out.println("Built-in themes: " + builtin);

        // Pick a theme constant and read its config (real API: getBuiltinTheme)
        String themeName = ThemeManager.THEME_BUSINESS;
        Map<String, Object> config = ThemeManager.getBuiltinTheme(themeName);
        System.out.println("Theme '" + themeName + "' keys: " + config.keySet());

        // Instance API: setTheme / getCurrentConfig / getColorPalette
        ThemeManager manager = new ThemeManager(ThemeManager.THEME_SEABORN);
        System.out.println("Current theme: " + manager.getCurrentTheme());
        String[] palette = manager.getColorPalette();
        System.out.println("Palette size: " + palette.length + ", first: " + palette[0]);

        // Register a custom gradient theme (real API: createGradientTheme + registerCustomTheme)
        ThemeManager.Theme custom = ThemeManager.createGradientTheme(
            "sunset", "#FF6B6B", "#4ECDC4", "#FFFFFF");
        ThemeManager.registerCustomTheme("sunset", custom);

        // Generate sample OHLC financial data
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [open, close, low, high]
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> ohlcData = Linalg.matrix(ohlcArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");

        // Themed candlestick chart (theme string passed to Plots.of)
        Plots.of(1000, 600, themeName)
            .candlestick(ohlcData, dates)
            .title("Themed candlestick", "Business theme")
            .xlabel("Date")
            .ylabel("Price (USD)")
            .show();

        // Style constants from the theme palette, applied to a line chart
        PlotStyle themedStyle = new PlotStyle()
            .color(palette[0])
            .lineWidth(2.0);

        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        Plots.of(800, 600, ThemeManager.THEME_SEABORN)
            .line(x, y, themedStyle)
            .title("Theme palette style")
            .show();
    }
}
```

---

## Part 7: Advanced Application Scenarios

### Financial Data Analysis

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class FinancialDataAnalysisExample {
    public static void main(String[] args) {
        // Generate stock price data
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [open, close, low, high]
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140},
            {130, 140, 125, 145},
            {140, 135, 130, 150},
            {135, 145, 130, 155}
        };
        IMatrix<Double> ohlcData = Linalg.matrix(ohlcArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", 
                                          "2024-01-04", "2024-01-05", "2024-01-08", 
                                          "2024-01-09", "2024-01-10");
        
        // Create candlestick chart
        Plots.of(1200, 600, "dark")
            .candlestick(ohlcData, dates)
            .title("Stock price candlestick", "Stock price analysis Jan 2024")
            .xlabel("Date")
            .ylabel("Price (USD)")
            .show();
        
        // Create volume bar chart
        IVector<Double> volume = Linalg.vector(new double[]{1000, 1200, 800, 1500, 1100, 1300, 900, 1400});
        Plots.of(1200, 300, "dark")
            .bar(volume)
            .title("Volume analysis", "Volume for each date")
            .xlabel("Date")
            .ylabel("Volume (lots)")
            .show();
    }
}
```

### Scientific Experiment Data Visualization

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;

public class ScientificDataVisualizationExample {
    public static void main(String[] args) {
        // Generate experiment data
        double[] time = new double[100];
        double[] temperature = new double[100];
        double[] pressure = new double[100];
        double[] concentration = new double[100];
        
        for (int i = 0; i < 100; i++) {
            time[i] = i * 0.1;
            temperature[i] = 20 + 10 * Math.sin(i * 0.1) + (Math.random() - 0.5) * 2;
            pressure[i] = 1.0 + 0.5 * Math.cos(i * 0.1) + (Math.random() - 0.5) * 0.1;
            concentration[i] = 0.5 + 0.3 * Math.sin(i * 0.2) + (Math.random() - 0.5) * 0.05;
        }
        
        IVector<Double> timeVec = Linalg.vector(time);
        IVector<Double> tempVec = Linalg.vector(temperature);
        IVector<Double> pressVec = Linalg.vector(pressure);
        IVector<Double> concVec = Linalg.vector(concentration);
        
        // Create multi-subplot layout
        IPlot plot = Plots.of(1200, 800);
        
        // Temperature curve
        plot.line(timeVec, tempVec, "r-")
            .title("Experiment data monitor", "Temperature, pressure, concentration over time")
            .xlabel("Time (hour)")
            .ylabel("Temperature (°C)");
        
        // Pressure curve
        plot.line(timeVec, pressVec, "b--")
            .ylabel("Pressure (atm)");
        
        // Concentration scatter
        plot.scatter(timeVec, concVec, "go")
            .ylabel("Concentration (mol/L)");
        
        plot.show();
    }
}
```

### Business Intelligence Dashboard

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BusinessIntelligenceDashboardExample {
    public static void main(String[] args) {
        // Sales data
        IVector<Double> salesData = Linalg.vector(new double[]{120, 135, 148, 162, 175, 189, 203, 218, 234, 251, 268, 285});

        // Create sales trend chart
        Plots.of(1000, 400)
            .line(salesData, "b-o")
            .title("Annual sales trend", "Monthly sales 2024")
            .xlabel("Month")
            .ylabel("Sales (10k USD)")
            .show();
        
        // Product distribution pie chart
        IVector<Double> productData = Linalg.vector(new double[]{35, 25, 20, 15, 5});
        Plots.of(600, 400)
            .pie(productData)
            .title("Product market share", "Sales share per product line")
            .show();
        
        // Regional comparison bar chart
        IVector<Double> regionData = Linalg.vector(new double[]{180, 220, 195, 250, 210});
        Plots.of(800, 400)
            .bar(regionData)
            .title("Regional sales comparison", "Sales by region")
            .xlabel("Region")
            .ylabel("Sales (10k USD)")
            .show();
        
        // Performance metric gauge
        Plots.of(400, 400)
            .gauge(85.5, 100.0, 0.0)
            .title("Customer satisfaction", "Current satisfaction metric")
            .show();
    }
}
```

### Machine Learning Model Visualization

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MachineLearningVisualizationExample {
    public static void main(String[] args) {
        // Generate classification data
        double[] x1 = new double[200];
        double[] x2 = new double[200];
        String[] labels = new String[200];
        
        for (int i = 0; i < 200; i++) {
            if (i < 100) {
                x1[i] = Math.random() * 2 + 1;
                x2[i] = Math.random() * 2 + 1;
                labels[i] = "Category A";
            } else {
                x1[i] = Math.random() * 2 + 3;
                x2[i] = Math.random() * 2 + 3;
                labels[i] = "Category B";
            }
        }
        
        IVector<Double> x1Vec = Linalg.vector(x1);
        IVector<Double> x2Vec = Linalg.vector(x2);
        List<String> labelList = Arrays.asList(labels);
        
        // Create classification scatter
        Plots.of(800, 600)
            .scatter(x1Vec, x2Vec, labelList)
            .title("Classification data distribution", "Binary classification dataset")
            .xlabel("Feature 1")
            .ylabel("Feature 2")
            .show();
        
        // Generate model performance data
        double[] epochs = new double[50];
        double[] trainLoss = new double[50];
        double[] valLoss = new double[50];
        double[] accuracy = new double[50];
        
        for (int i = 0; i < 50; i++) {
            epochs[i] = i + 1;
            trainLoss[i] = 1.0 * Math.exp(-i * 0.1) + 0.1 + Math.random() * 0.05;
            valLoss[i] = 1.2 * Math.exp(-i * 0.08) + 0.15 + Math.random() * 0.05;
            accuracy[i] = 1.0 - 0.8 * Math.exp(-i * 0.1) + Math.random() * 0.02;
        }
        
        IVector<Double> epochsVec = Linalg.vector(epochs);
        IVector<Double> trainLossVec = Linalg.vector(trainLoss);
        IVector<Double> valLossVec = Linalg.vector(valLoss);
        IVector<Double> accuracyVec = Linalg.vector(accuracy);
        
        // Create training process chart
        IPlot plot = Plots.of(1000, 600);
        plot.line(epochsVec, trainLossVec, "r-")
            .title("Model training process", "Loss and accuracy over training")
            .xlabel("Training epoch")
            .ylabel("Loss");
        
        plot.line(epochsVec, valLossVec, "b--")
            .ylabel("Loss");
        
        plot.line(epochsVec, accuracyVec, "g:")
            .ylabel("Accuracy");
        
        plot.show();
    }
}
```

---

## Part 8: Extended 2D Charts

The examples in this part use the `IPlot` extended 2D API.

### Area & Step Charts

#### Area Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class AreaChartExample {
    public static void main(String[] args) {
        // Generate time series data
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 25, 18, 35, 28, 42, 38, 55, 48, 62});
        
        // Area chart - fill under the line
        Plots.of(800, 600)
            .area(x, y)
            .title("Cumulative Sales Trend")
            .xlabel("Month")
            .ylabel("Sales")
            .saveAsHtml("area_chart.html");
    }
}
```

#### Step Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class StepChartExample {
    public static void main(String[] args) {
        // Step data (price changes, state switches)
        IVector<Double> x = Linalg.vector(new double[]{0, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 10, 15, 15, 12, 12});
        
        // Step chart - horizontal then vertical
        Plots.of(800, 600)
            .step(x, y)
            .title("Step Changes (Post-step)")
            .saveAsHtml("step_chart.html");
    }
}
```

### Advanced Bar Charts

#### Horizontal Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class HorizontalBarExample {
    public static void main(String[] args) {
        List<String> categories = List.of("Product A", "Product B", "Product C", "Product D", "Product E");
        IVector<Double> values = Linalg.vector(new double[]{450, 380, 320, 290, 210});
        
        // Horizontal bar chart - categories on Y axis
        Plots.of(800, 600)
            .barh(categories, values)
            .title("Sales by Product (Horizontal)")
            .saveAsHtml("barh_chart.html");
    }
}
```

#### Stacked Bar Chart

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class StackedBarExample {
    public static void main(String[] args) {
        List<String> quarters = List.of("Q1", "Q2", "Q3", "Q4");
        
        // Multi-layer data per quarter
        double[][] data = {
            {120, 150, 180, 200},  // Online sales
            {80, 90, 100, 110}     // Offline sales
        };
        IMatrix<Double> values = Linalg.matrix(data);
        List<String> layers = List.of("Online", "Offline");
        
        Plots.of(800, 600)
            .barStacked(quarters, values, layers)
            .title("Quarterly Sales by Channel (Stacked)")
            .saveAsHtml("stacked_bar.html");
    }
}
```

### Advanced Scatter Plots

#### Bubble Scatter Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BubbleScatterExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{10, 20, 30, 40, 50});
        IVector<Double> y = Linalg.vector(new double[]{15, 25, 35, 45, 55});
        
        // Third dimension: bubble size
        IVector<Double> sizes = Linalg.vector(new double[]{100, 200, 300, 400, 500});
        
        Plots.of(800, 600)
            .scatter(x, y, sizes)
            .title("Bubble Chart (Size = Market Share)")
            .saveAsHtml("bubble_scatter.html");
    }
}
```

#### Regression Plot

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class RegressionPlotExample {
    public static void main(String[] args) {
        // Generate correlated data
        java.util.Random rand = new java.util.Random(42);
        int n = 50;
        double[] xData = new double[n];
        double[] yData = new double[n];
        
        for (int i = 0; i < n; i++) {
            xData[i] = i;
            yData[i] = 2 * i + 10 + rand.nextGaussian() * 5;
        }
        
        // Scatter + regression line (no confidence band)
        Plots.of(800, 600)
            .regplot(Linalg.vector(xData), Linalg.vector(yData))
            .title("Linear Regression (y = 2x + 10)")
            .saveAsHtml("regplot_basic.html");
            
        // Regression plot with confidence band
        Plots.of(800, 600)
            .regplot(Linalg.vector(xData), Linalg.vector(yData), true)  // true = show confidence band
            .title("Linear Regression with Confidence Band")
            .saveAsHtml("regplot_confidence.html");
    }
}
```

#### Error Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ErrorBarExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 15, 13, 18, 16});
        
        // Error values
        IVector<Double> errors = Linalg.vector(new double[]{1.5, 2.0, 1.8, 2.2, 1.6});
        
        Plots.of(800, 600)
            .errorbar(x, y, errors)
            .title("Measurements with Error Bars")
            .saveAsHtml("errorbar_chart.html");
    }
}
```

### Statistical Distribution Charts

#### KDE Plot

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class KdePlotExample {
    public static void main(String[] args) {
        // Generate bimodal distribution data
        java.util.Random rand = new java.util.Random(42);
        double[] data = new double[1000];
        for (int i = 0; i < 1000; i++) {
            data[i] = rand.nextBoolean() ? rand.nextGaussian() * 2 + 5 : rand.nextGaussian() * 2 + 10;
        }
        
        Plots.of(800, 600)
            .kdeplot(Linalg.vector(data))  // Default 256 grid points, automatic bandwidth
            .title("KDE: Bimodal Distribution")
            .saveAsHtml("kde_chart.html");
            
        // Custom parameters
        Plots.of(800, 600)
            .kdeplot(Linalg.vector(data), 512, 0.5)  // 512 grid points, bandwidth 0.5
            .title("KDE: Custom Parameters")
            .saveAsHtml("kde_custom.html");
    }
}
```

#### QQ Plot

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class QqPlotExample {
    public static void main(String[] args) {
        // Generate normal distribution data
        IVector<Double> normalData = Linalg.randn(200);
        
        // QQ plot - check whether data is normal
        Plots.of(800, 600)
            .qqplot(normalData)
            .title("QQ Plot: Normal Distribution Check")
            .saveAsHtml("qqplot_normal.html");
    }
}
```

### Multi-variable Analysis

#### Pair Plot

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;
import java.util.Random;
import com.yishape.lab.math.plot.PairplotDiagonal;

public class PairPlotExample {
    public static void main(String[] args) {
        // Generate multivariate data (iris-like)
        java.util.Random rand = new java.util.Random(42);
        int n = 150;
        double[][] data = new double[n][4];
        
        for (int i = 0; i < n; i++) {
            data[i][0] = 5 + rand.nextGaussian();   // Sepal Length
            data[i][1] = 3 + rand.nextGaussian() * 0.5;   // Sepal Width
            data[i][2] = 4 + rand.nextGaussian() * 0.7;   // Petal Length
            data[i][3] = 1.5 + rand.nextGaussian() * 0.3;   // Petal Width
        }
        IMatrix<Double> matrix = Linalg.matrix(data);
        List<String> columns = List.of("Sepal L", "Sepal W", "Petal L", "Petal W");
        
        // Pair plot - KDE on diagonal
        Plots.of(1000, 1000)
            .pairplot(matrix, columns, PairplotDiagonal.KDE)
            .title("Pair Plot: Iris-like Data")
            .saveAsHtml("pairplot_kde.html");
            
        // Histograms on diagonal
        Plots.of(1000, 1000)
            .pairplot(matrix, columns, PairplotDiagonal.HIST)
            .title("Pair Plot: Diagonal Histograms")
            .saveAsHtml("pairplot_hist.html");
    }
}
```

#### Joint Plot

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;
import com.yishape.lab.math.plot.JointplotMarginal;

public class JointPlotExample {
    public static void main(String[] args) {
        // Generate correlated data
        java.util.Random rand = new java.util.Random(42);
        int n = 300;
        double[] x = new double[n];
        double[] y = new double[n];
        
        for (int i = 0; i < n; i++) {
            x[i] = rand.nextGaussian();
            y[i] = x[i] * 0.8 + rand.nextGaussian() * 0.5;
        }
        
        // Joint plot - KDE marginals
        Plots.of(800, 800)
            .jointplot(Linalg.vector(x), Linalg.vector(y), JointplotMarginal.KDE)
            .title("Joint Plot: X vs Y (KDE Marginals)")
            .saveAsHtml("jointplot_kde.html");
            
        // Histogram marginals
        Plots.of(800, 800)
            .jointplot(Linalg.vector(x), Linalg.vector(y), JointplotMarginal.HIST)
            .title("Joint Plot: X vs Y (Histogram Marginals)")
            .saveAsHtml("jointplot_hist.html");
    }
}
```

### Combined Charts

#### Dual Y-Axis Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class DualYAxisExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        
        // Left Y-axis data (temperature)
        IVector<Double> temperature = Linalg.vector(new double[]{22, 24, 26, 28, 30, 32, 31, 29, 27, 25});
        
        // Right Y-axis data (humidity) - different scale
        IVector<Double> humidity = Linalg.vector(new double[]{45, 50, 55, 60, 65, 70, 68, 62, 58, 52});
        
        Plots.of(900, 600)
            .lineWithSecondaryY(x, temperature, humidity)
            .ylabel("Temperature (°C)")      // Left Y-axis label
            .y2label("Humidity (%)")          // Right Y-axis label
            .title("Temperature vs Humidity (Dual Y-Axis)")
            .saveAsHtml("dual_y_axis.html");
    }
}
```

#### Subplots

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class SubplotsExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.linspace(0, 10, 100);
        IVector<Double> y1 = x.map(v -> Math.sin(v));
        IVector<Double> y2 = x.map(v -> Math.cos(v));
        IVector<Double> y3 = x.map(v -> Math.sin(v) * Math.cos(v));
        IVector<Double> y4 = x.map(v -> Math.sin(v) + Math.cos(v));
        
        // Create 2x2 subplot grid
        Plots.subplots(2, 2)
            .title("2x2 Subplot Grid")
            // First subplot (0,0)
            .subplot(0, 0)
            .line(x, y1)
            .title("sin(x)")
            // Second subplot (0,1)
            .subplot(0, 1)
            .line(x, y2)
            .title("cos(x)")
            // Third subplot (1,0)
            .subplot(1, 0)
            .line(x, y3)
            .title("sin(x)*cos(x)")
            // Fourth subplot (1,1)
            .subplot(1, 1)
            .line(x, y4)
            .title("sin(x)+cos(x)")
            .saveAsHtml("subplots_2x2.html");
    }
}
```

---

## Part 9: 3D Data Visualization

> **Caution**: `Plots.of3d(...)` requires the optional `yishape-plot-ext` artifact (both the JavaFx and ECharts GL 3D providers live there). Without it every 3D example throws `PlotException: Plot backend JavaFx requires optional library yishape-plot-ext` (measured on all 17 3D examples in this document). The examples below compile against the real `I3dPlot` API (`scatter3d` / `surface3d` / `saveAsHtml` / `title(String, String)`); add `yishape-plot-ext` to the classpath before running.

### 3D Chart Basics

#### 3D Backend Selection

> **Caution**: `Plots.ofEcharts(...)` and `Plots.ofJavaFx(...)` throw without the optional `yishape-plot-ext` artifact (measured at HEAD). Use `Plots.of()` or `Plots.ofSvg()` for the built-in SVG backend; `Plots.of3d(...)` needs plot-ext too.

> **Note**: `.show()` opens an interactive window and needs a display. Headless / CI runs should use `saveAsSvg(...)` or `saveAsPng(...)` instead — the Quick Start and the verification runs behind this document use `saveAsSvg`.

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotProvider;
import com.yishape.lab.math.plot.Plots;

public class BackendSelectionExample {
    public static void main(String[] args) {
        // 2D: default provider is SVG (PlotProvider.Svg) — always available
        Plots.setProvider(PlotProvider.Svg);
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        IPlot svgPlot = Plots.of(800, 600)
            .line(x, y)
            .title("SVG backend (built-in)");
        svgPlot.saveAsSvg("backend_svg.svg");

        // Explicit SVG factory (equivalent to Plots.of() with the default provider)
        Plots.ofSvg(800, 600)
            .line(x, y)
            .title("ofSvg() factory")
            .saveAsSvg("backend_ofsvg.svg");

        // 3D: Plots.setProvider3d(JavaFx | EchartsGL) selects the backend, but BOTH
        // 3D providers live in the optional yishape-plot-ext artifact. Without it,
        // Plots.of3d(...) throws PlotException ("Plot backend ... requires optional
        // library yishape-plot-ext"). Add yishape-plot-ext to the classpath before
        // calling of3d().
        //
        // Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
        // I3dPlot desktopPlot = Plots.of3d(800, 600);
    }
}
```

#### Basic 3D Scatter Plot

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Basic3DScatterExample {
    public static void main(String[] args) {
        // Generate 3D Gaussian distribution data
        IVector<Double> x = Linalg.randn(200);
        IVector<Double> y = Linalg.randn(200);
        IVector<Double> z = Linalg.randn(200);
        
        // ECharts GL backend: interactive web charts
        Plots.of3d(800, 600, "dark")
            .scatter3d(x, y, z)
            .title("3D Gaussian Cloud")
            .xlabel("X Axis")
            .ylabel("Y Axis")
            .zlabel("Z Axis")
            .saveAsHtml("3d_scatter.html");
            
        System.out.println("Interactive 3D chart written: 3d_scatter.html");
    }
}
```

#### 3D Scatter with Groups

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;
import java.util.stream.IntStream;

public class Grouped3DScatterExample {
    public static void main(String[] args) {
        // Generate spiral data
        int n = 150;
        IVector<Double> t = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> i * 0.1).toArray());
        IVector<Double> x = t.map(v -> v * Math.cos(v));
        IVector<Double> y = t.map(v -> v * Math.sin(v));
        IVector<Double> z = t.map(v -> v);
        
        // Create group labels
        List<String> hue = IntStream.range(0, n)
            .mapToObj(i -> "Section" + (i / 50))
            .toList();
        
        Plots.of3d(900, 700)
            .scatter3d(x, y, z, hue)
            .title("3D Spiral with Groups", "Colored by section")
            .saveAsHtml("3d_spiral.html");
    }
}
```

#### 3D Bubble Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Bubble3DExample {
    public static void main(String[] args) {
        int n = 80;
        IVector<Double> x = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> i * 0.2).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> Math.sin(i * 0.2)).toArray());
        IVector<Double> z = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> Math.cos(i * 0.18)).toArray());
        
        // Fourth dimension: bubble size
        IVector<Double> sizes = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> 20 + i * 2).toArray());
        
        Plots.of3d(800, 600)
            .scatterBubble3d(x, y, z, sizes)
            .title("3D Bubble Chart")
            .saveAsHtml("3d_bubble.html");
    }
}
```

### 3D Surfaces & Terrain

#### 3D Surface Plot

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Surface3DExample {
    public static void main(String[] args) {
        // Create grid data
        int nx = 30, ny = 25;
        IVector<Double> x = Linalg.vector(IntStream.range(0, nx)
            .mapToDouble(i -> i * 0.2).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, ny)
            .mapToDouble(j -> j * 0.2).toArray());
        
        // Compute Z values: z = sin(2x) * cos(2y)
        double[][] zd = new double[nx][ny];
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                zd[i][j] = Math.sin(x.get(i) * 2) * Math.cos(y.get(j) * 2);
            }
        }
        IMatrix<Double> z = Linalg.matrix(zd);
        
        // Basic surface chart
        Plots.of3d(900, 700, "dark")
            .surface3d(x, y, z)
            .title("3D Surface: z = sin(2x) * cos(2y)")
            .saveAsHtml("surface_basic.html");
            
        // Surface chart with bottom contour
        Plots.of3d(900, 700, "dark")
            .surface3d(x, y, z, true)  // true = show bottom contour
            .title("3D Surface with Contour")
            .saveAsHtml("surface_contour.html");
    }
}
```

#### 3D Contour Plot

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Contour3DExample {
    public static void main(String[] args) {
        int nx = 25, ny = 20;
        IVector<Double> x = Linalg.vector(IntStream.range(0, nx)
            .mapToDouble(i -> i * 0.3).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, ny)
            .mapToDouble(j -> j * 0.3).toArray());
        
        // Create mountain peak data
        double[][] zd = new double[nx][ny];
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                double dx = x.get(i) - 3;
                double dy = y.get(j) - 3;
                zd[i][j] = 10 * Math.exp(-(dx*dx + dy*dy) / 4);
            }
        }
        IMatrix<Double> z = Linalg.matrix(zd);
        
        Plots.of3d(800, 600)
            .contour3d(x, y, z)
            .title("3D Contour Lines")
            .saveAsHtml("contour3d.html");
    }
}
```

#### 3D Terrain Plot

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Terrain3DExample {
    public static void main(String[] args) {
        // Create DEM-like terrain data
        int nx = 40, ny = 35;
        IVector<Double> x = Linalg.vector(IntStream.range(0, nx)
            .mapToDouble(i -> i * 0.5).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, ny)
            .mapToDouble(j -> j * 0.5).toArray());
        
        double[][] elevation = new double[nx][ny];
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                // Composite noise simulating terrain
                double e = Math.sin(i * 0.3) * Math.cos(j * 0.2) * 5
                    + Math.sin(i * 0.1 + j * 0.1) * 10
                    + Math.random() * 2;
                elevation[i][j] = e;
            }
        }
        IMatrix<Double> z = Linalg.matrix(elevation);
        
        Plots.of3d(1000, 800, "dark")
            .terrain3d(x, y, z)
            .title("3D Terrain / DEM Visualization")
            .saveAsHtml("terrain3d.html");
    }
}
```

### 3D Bar & Statistical Charts

#### 3D Bar Chart with Various Shapes

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.I3dPlot;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class Bar3DShapesExample {
    public static void main(String[] args) {
        List<String> categories = List.of("Q1", "Q2", "Q3", "Q4");
        IVector<Double> values = Linalg.vector(new double[]{120, 200, 150, 180});
        
        // BOX extrusion (cuboid, default)
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.BOX)
            .title("3D Bar Chart - BOX Style")
            .saveAsHtml("bar3d_box.html");
            
        // CYLINDER extrusion (cylinder)
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.CYLINDER)
            .title("3D Bar Chart - CYLINDER Style")
            .saveAsHtml("bar3d_cylinder.html");
            
        // CONE extrusion (cone)
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.CONE)
            .title("3D Bar Chart - CONE Style")
            .saveAsHtml("bar3d_cone.html");
    }
}
```

#### Grouped 3D Bar Chart

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.I3dPlot;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class GroupedBar3DExample {
    public static void main(String[] args) {
        // Create grouped data
        List<String> quarters = List.of("Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4");
        IVector<Double> sales = Linalg.vector(new double[]{
            100, 120,  // Q1: East, West
            110, 140,  // Q2: East, West
            130, 150,  // Q3: East, West
            160, 180   // Q4: East, West
        });
        List<String> regions = List.of("East", "West", "East", "West", 
                                        "East", "West", "East", "West");
        
        Plots.of3d(900, 700)
            .bar3d(quarters, sales, regions, I3dPlot.BarExtrusion3D.BOX)
            .title("Quarterly Sales by Region (3D)")
            .saveAsHtml("bar3d_grouped.html");
    }
}
```

#### 3D Histogram

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class Histogram3DExample {
    public static void main(String[] args) {
        // Generate 2D correlated data
        java.util.Random rand = new java.util.Random(42);
        int n = 2000;
        double[] xData = new double[n];
        double[] yData = new double[n];
        
        for (int i = 0; i < n; i++) {
            double x = rand.nextGaussian();
            xData[i] = x;
            yData[i] = 0.6 * x + 0.4 * rand.nextGaussian();  // Correlation
        }
        
        IVector<Double> x = Linalg.vector(xData);
        IVector<Double> y = Linalg.vector(yData);
        
        Plots.of3d(800, 600)
            .hist3d(x, y, 15, 12)  // 15x12 bins
            .title("3D Joint Histogram")
            .saveAsHtml("hist3d.html");
    }
}
```

### 3D Field Data Visualization

#### 3D Vector Field

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class VectorField3DExample {
    public static void main(String[] args) {
        // Create grid sample points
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
                    // Define vector field: v = [sin(y), -cos(x), 0.15]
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
    }
}
```

#### 3D Streamlines

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Streamlines3DExample {
    public static void main(String[] args) {
        // Use the same grid as the vector field
        int g = 4;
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
                    x[idx] = i;
                    y[idx] = j;
                    z[idx] = k;
                    // Rotating vector field
                    u[idx] = y[idx] - 1.5;
                    v[idx] = -(x[idx] - 1.5);
                    w[idx] = 0.1;
                    idx++;
                }
            }
        }
        
        Plots.of3d(900, 700, "dark")
            .streamlines3d(
                Linalg.vector(x), Linalg.vector(y), Linalg.vector(z),
                Linalg.vector(u), Linalg.vector(v), Linalg.vector(w)
            )
            .title("3D Streamlines")
            .saveAsHtml("streamlines3d.html");
    }
}
```

### Advanced 3D Charts

#### 3D Graph

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class Graph3DExample {
    public static void main(String[] args) {
        // Define nodes
        List<Map<String, Object>> nodes = new ArrayList<>();
        for (int i = 0; i < 8; i++) {
            Map<String, Object> node = new HashMap<>();
            node.put("x", (i % 4) * 2.0);  // X coordinate
            node.put("y", (i / 4) * 2.0);  // Y coordinate
            node.put("z", (i % 2) * 1.0);  // Z coordinate
            node.put("name", "Node" + i);
            nodes.add(node);
        }
        
        // Define links
        List<Map<String, Object>> links = new ArrayList<>();
        links.add(Map.of("source", 0, "target", 1));
        links.add(Map.of("source", 1, "target", 2));
        links.add(Map.of("source", 2, "target", 3));
        links.add(Map.of("source", 0, "target", 4));
        links.add(Map.of("source", 4, "target", 5));
        links.add(Map.of("source", 5, "target", 6));
        links.add(Map.of("source", 6, "target", 7));
        links.add(Map.of("source", 3, "target", 7));
        
        Plots.of3d(800, 600)
            .graph3d(nodes, links)
            .title("3D Network Graph")
            .saveAsHtml("graph3d.html");
    }
}
```

#### 3D Radar Chart

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class Radar3DExample {
    public static void main(String[] args) {
        // Multi-metric comparison of two product groups
        double[][] data = {
            {0.8, 0.6, 0.9, 0.7},  // Product A
            {0.5, 0.8, 0.4, 0.85}  // Product B
        };
        IMatrix<Double> matrix = Linalg.matrix(data);
        List<String> indicators = List.of("Performance", "Price", "Quality", "UX");
        List<String> products = List.of("Product A", "Product B");
        
        Plots.of3d(800, 600)
            .radar3d(matrix, indicators, products)
            .title("Product Comparison (3D Radar)")
            .saveAsHtml("radar3d.html");
    }
}
```

### 3D Performance & Large Data

#### Automatic Sampling for Large Datasets

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class LargeData3DExample {
    public static void main(String[] args) {
        // Generate 10000 data points
        IVector<Double> x = Linalg.randn(10000);
        IVector<Double> y = Linalg.randn(10000);
        IVector<Double> z = Linalg.randn(10000);
        
        // Auto-enable downsampling above 2000 points
        Plots.of3d(800, 600)
            .scatter3d(x, y, z)
            .title("Large Dataset: 10,000 points (Auto-sampled to ~5,000)")
            .saveAsHtml("large_data_3d.html");
            
        // Check downsampling notice
    }
}
```

#### Controlling Detail with LOD Levels

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;

public class LOD3DExample {
    public static void main(String[] args) {
        // Prepare a large 3D point cloud
        int n = 5000;
        double[][] data = new double[n][3];
        for (int i = 0; i < n; i++) {
            data[i] = new double[]{
                Math.random() * 100,
                Math.random() * 100,
                Math.random() * 100
            };
        }

        // Manual LOD sampling: keep every k-th point (medium level)
        int stride = 5;
        int sampledCount = (n + stride - 1) / stride;
        double[] sx = new double[sampledCount];
        double[] sy = new double[sampledCount];
        double[] sz = new double[sampledCount];
        int idx = 0;
        for (int i = 0; i < n; i += stride) {
            sx[idx] = data[i][0];
            sy[idx] = data[i][1];
            sz[idx] = data[i][2];
            idx++;
        }
        System.out.println("Original: " + n + " points");
        System.out.println("Sampled: " + idx + " points (stride=" + stride + ")");

        // Use sampled data in a 3D scatter chart
        IVector<Double> x = Linalg.vector(Arrays.copyOf(sx, idx));
        IVector<Double> y = Linalg.vector(Arrays.copyOf(sy, idx));
        IVector<Double> z = Linalg.vector(Arrays.copyOf(sz, idx));
        Plots.of3d(800, 600)
            .scatter3d(x, y, z)
            .title("LOD sampled 3D scatter", "stride=" + stride)
            .saveAsHtml("lod3d_sampled.html");
    }
}
```

### 3D Chart Themes & Styles

#### Applying 3D Themes

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Theme3DExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.randn(100);
        IVector<Double> y = Linalg.randn(100);
        IVector<Double> z = Linalg.randn(100);
        
        // Dark theme
        Plots.of3d(800, 600, "dark")
            .scatter3d(x, y, z)
            .title("Dark Theme 3D")
            .saveAsHtml("3d_dark.html");
            
        // Futuristic theme
        Plots.of3d(800, 600, "futuristic")
            .scatter3d(x, y, z)
            .title("Futuristic Theme 3D")
            .saveAsHtml("3d_futuristic.html");
            
        // Academic theme
        Plots.of3d(800, 600, "academic")
            .scatter3d(x, y, z)
            .title("Academic Theme 3D")
            .saveAsHtml("3d_academic.html");
    }
}
```

---

**Data Visualization Examples** - Make data visualization simpler!

---

## Summary

This document systematically introduces various functions of the data visualization package in order from simple to complex. Through progressive learning, you can:

- **Master the basics**: Start with the simplest charts and gradually build visualization foundations
- **Apply in practice**: Learn usage scenarios of different charts through real cases
- **Advance and improve**: Master advanced features and professional applications
- **Use flexibly**: Choose appropriate visualization solutions based on actual needs
- **Data analysis**: Master data distribution analysis and statistical visualization methods
- **Style customization**: Learn to use the complete style system for chart beautification
- **Theme management**: Master built-in theme constants, `getBuiltinTheme` lookup, custom theme registration, and palette application

---

## Learning Path Recommendations

### Beginner Path

1. Start from Part 1 and master basic chart creation
2. Understand the data structures and basic configuration
3. Practice simple data visualization

### Intermediate Path

1. Master multi-group comparison and grouped charts
2. Learn data-distribution analysis methods
3. Understand when each chart type applies
4. Master box plots and violin plots
5. Learn statistical chart applications

### Advanced Path

1. Master complex charts and specialized visualizations
2. Learn custom configuration and themes
3. Understand performance optimization and error handling

### Professional Path

1. Master every chart type and advanced feature
2. Choose the right visualization for a given business need
3. Handle complex analysis and visualization tasks

---

## See Also

- [Visualization-Plotting](../Visualization-Plotting.md) — topic guide for the `Plots` facade
- [plot-gallery](../plot-gallery.md) — rendered gallery of chart types
- [Time-Series-Examples](Time-Series-Examples.md) — time series analysis examples
