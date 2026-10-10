# 数据可视化使用示例

[English](../../en/examples/Visualization-Plotting-Examples.md) | **简体中文**

## 概述

本文档按照从简单到复杂的顺序，系统性地编排了 `Plots` 数据可视化门面的详细使用示例；每个级别都包含相应的理论背景、实践示例和进阶指导。

## 目录

- [概述](#概述)
- [快速上手](#快速上手)
- [第一部分：入门基础](#第一部分入门基础)
- [第二部分：基础应用](#第二部分基础应用)
- [第三部分：中级应用](#第三部分中级应用)
- [第四部分：高级应用](#第四部分高级应用)
- [第五部分：专业应用](#第五部分专业应用)
- [高级配置和自定义](#高级配置和自定义)
- [错误处理和性能优化](#错误处理和性能优化)
- [第六部分：样式系统](#第六部分样式系统)
- [第七部分：高级应用场景](#第七部分高级应用场景)
- [第八部分：扩展二维图表](#第八部分扩展二维图表)
- [第九部分：三维数据可视化](#第九部分三维数据可视化)
- [总结](#总结)
- [学习路径建议](#学习路径建议)
- [相关文档](#相关文档)

> 附录性的 **扩展二维 / 三维** 小节曾误标为第四、五部分，已改名为第八、第九部分以免与正文重复。

---

## 快速上手

最小完整示例——5 个点的线图，导出为 SVG（无需显示器）：

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class PlottingQuickStart {
    public static void main(String[] args) {
        // 生成简单的数据
        double[] data = {1, 2, 3, 4, 5};
        IVector<Double> y = Linalg.vector(data);

        // 最小完整图表：折线 + 标题，导出 SVG
        Plots.of(800, 600)
            .line(y)
            .title("我的第一个图表")
            .saveAsSvg("first_chart.svg");
    }
}
```

`Plots.of(width, height)` 在内置 SVG 后端上构建二维图表。链式调用图表方法（`line`、`scatter`、`bar` 等），再设置 `title` / `xlabel` / `ylabel`。最后用 `saveAsSvg(path)` 或 `saveAsPng(path)` 导出；`.show()` 会打开交互窗口，需要显示器。

---

## 第一部分：入门基础

### 1.1 环境准备和基本概念

#### 创建第一个图表

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class FirstChartExample {
    public static void main(String[] args) {
        // 生成简单的数据
        double[] data = {1, 2, 3, 4, 5};
        IVector<Double> y = Linalg.vector(data);
        
        // 使用流式API创建图表
        Plots.of(800, 600)
            .line(y)
            .title("我的第一个图表")
            .show();
    }
}
```

### 1.2 单向量线图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class SingleVectorLineExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // 使用流式API创建线图
        Plots.of(800, 600)
            .line(y)
            .title("销售趋势图")
            .xlabel("时间（月）")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

### 1.3 基础散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BasicScatterExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // 使用流式API创建散点图
        Plots.of(800, 600)
            .scatter(x, y)
            .title("身高体重关系图")
            .xlabel("身高（cm）")
            .ylabel("体重（kg）")
            .show();
    }
}
```

### 1.4 样式系统示例

#### 基础样式表达式

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BasicStyleExpressionExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // 使用样式字符串创建图表
        Plots.of(800, 600)
            .line(x, y, "r-")  // 红色实线
            .title("样式表达式示例")
            .show();
        
        // 散点图样式
        Plots.of(800, 600)
            .scatter(x, y, "ko")  // 黑色圆圈
            .title("散点图样式示例")
            .show();
    }
}
```

#### PlotStyle 对象示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class PlotStyleExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // 创建自定义样式
        PlotStyle style = new PlotStyle()
            .color("#FF6B6B")
            .lineStyle("dashed")
            .lineWidth(3.0)
            .marker("s")
            .markerSize(8.0)
            .alpha(0.8)
            .label("我的数据");
        
        // 应用样式
        Plots.of(800, 600)
            .line(x, y, style)
            .title("PlotStyle 对象示例")
            .show();
    }
}
```

#### 调色板示例

> **警告**：SVG 后端不支持 `setPalette`（HEAD 实测）。下方可用替代是用 `ColorPalette.getPalette("matplotlib")` 显式读取调色板颜色，再作为 `PlotStyle` 颜色传入——已编译（`javac` exit 0）并运行（`java` exit 0）。实测标准输出：`Palette size: 10, C0: #1f77b4, C1: #ff7f0e`。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class PaletteExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y1 = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        IVector<Double> y2 = Linalg.vector(new double[]{15, 25, 20, 35, 30});

        // setPalette 的可用替代（SVG 后端不支持 setPalette）：
        // 用 ColorPalette 显式读取调色板颜色，再作为 PlotStyle 传入
        String[] palette = ColorPalette.getPalette("matplotlib");
        System.out.println("调色板大小：" + palette.length + "，C0：" + palette[0] + "，C1：" + palette[1]);

        IPlot plot = Plots.of(800, 600);
        plot.line(x, y1, new PlotStyle().color(palette[0]).lineStyle("solid"));
        plot.line(x, y2, new PlotStyle().color(palette[1]).lineStyle("dashed"));

        plot.title("调色板示例（显式颜色）")
            .show();
    }
}
```

#### 分组显示示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class GroupingExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> categories = Arrays.asList("A", "A", "A", "A", "A", "B", "B", "B", "B", "B");
        
        // 按颜色分组（自动分配颜色）
        Plots.of(800, 600)
            .line(x, y, categories)
            .title("分组显示示例")
            .show();
        
        // 多维分组（颜色 + 线条样式）
        List<String> hue = Arrays.asList("组1", "组1", "组2", "组2", "组1", "组1", "组2", "组2", "组1", "组1");
        List<String> lineStyle = Arrays.asList("solid", "solid", "dashed", "dashed", "solid", "solid", "dashed", "dashed", "solid", "solid");
        
        Plots.of(800, 600)
            .line(x, y, hue, lineStyle)
            .title("多维分组示例")
            .show();
    }
}
```

#### 样式系统示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class StyleSystemExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // 用 color、line、marker 和 alpha 构建 PlotStyle
        PlotStyle advancedStyle = new PlotStyle()
            .color("#3498DB")
            .lineStyle("solid")
            .lineWidth(2.5)
            .marker("o")
            .markerSize(6.0)
            .alpha(0.9);

        // 可通过 setProperty 附加额外属性
        advancedStyle.setProperty("emphasisColor", "#E74C3C");
        advancedStyle.setProperty("blurAlpha", 0.3);

        // 应用样式
        Plots.of(800, 600)
            .line(x, y, advancedStyle)
            .title("样式系统示例", "颜色、线型、标记与透明度")
            .xlabel("X轴")
            .ylabel("Y轴")
            .show();
    }
}
```

#### 智能颜色操作示例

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
        // 生成多系列数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        List<IVector<Double>> dataSeries = Arrays.asList(
            Linalg.vector(new double[]{10, 20, 15, 30, 25}),
            Linalg.vector(new double[]{15, 25, 20, 35, 30}),
            Linalg.vector(new double[]{8, 18, 12, 28, 22}),
            Linalg.vector(new double[]{12, 22, 17, 32, 27})
        );

        // 用 ColorPalette 渐变生成构建和谐色带
        String[] colorSeries = ColorPalette.generateAdvancedGradient(
            "#3498DB", "#E74C3C", dataSeries.size(), "linear");

        // 创建多系列图表
        IPlot plot = Plots.of(800, 600);
        for (int i = 0; i < dataSeries.size(); i++) {
            PlotStyle seriesStyle = new PlotStyle()
                .color(colorSeries[i])
                .lineWidth(2.0)
                .marker("o")
                .markerSize(5.0)
                .label("系列" + (i + 1));

            plot.line(x, dataSeries.get(i), seriesStyle);
        }

        plot.title("智能颜色系列", "来自 ColorPalette 的线性渐变")
            .xlabel("时间")
            .ylabel("数值")
            .show();
    }
}
```

#### 主题应用示例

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
        // 生成示例 OHLC 金融数据
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [开盘, 收盘, 最低, 最高]
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> ohlcData = Linalg.matrix(ohlcArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");

        // 选择内置主题常量（真实 API）
        String recommendedTheme = ThemeManager.THEME_BUSINESS;
        Map<String, Object> config = ThemeManager.getBuiltinTheme(recommendedTheme);
        System.out.println("主题键：" + config.keySet());

        // 创建主题化 K 线图
        Plots.of(1000, 600, recommendedTheme)
            .candlestick(ohlcData, dates)
            .title("主题K线图", "商务主题")
            .xlabel("日期")
            .ylabel("价格（元）")
            .show();

        // 使用主题调色板颜色的自定义样式
        ThemeManager manager = new ThemeManager(recommendedTheme);
        String[] palette = manager.getColorPalette();
        PlotStyle customStyle = new PlotStyle()
            .color(palette.length > 0 ? palette[0] : "#FF6B6B")
            .lineWidth(2.0);

        // 在同一主题下应用带样式的系列
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        Plots.of(800, 600, recommendedTheme)
            .line(x, y, customStyle)
            .title("主题样式融合示例")
            .show();
    }
}
```

---

## 第二部分：基础应用

### 2.1 双向量线图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class TwoVectorLineExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 35, 40, 45, 50, 55});
        
        // 使用流式API创建双向量线图
        Plots.of(800, 600)
            .line(x, y)
            .title("销售趋势图", "2024年各月销售数据")
            .xlabel("月份")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

### 2.2 多组散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupScatterExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> hue = Arrays.asList("产品A", "产品A", "产品A", "产品A", "产品A",
                                        "产品B", "产品B", "产品B", "产品B", "产品B");
        
        // 使用流式API创建多组散点图
        Plots.of(800, 600)
            .scatter(x, y, hue)
            .title("产品对比分析", "2024年各月产品销售对比")
            .xlabel("月份")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

### 2.3 饼图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class PieChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{30, 25, 20, 15, 10});
        
        // 使用流式API创建饼图
        Plots.of(600, 600)
            .pie(data)
            .title("市场份额分布", "2024年各产品线市场份额")
            .show();
    }
}
```

### 2.4 柱状图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BarChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // 使用流式API创建柱状图
        Plots.of(800, 600)
            .bar(data)
            .title("销售业绩对比", "2024年各季度销售数据")
            .xlabel("季度")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

---

## 第三部分：中级应用

### 3.1 分组柱状图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class GroupedBarChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> hue = Arrays.asList("组A", "组B", "组A", "组B", "组A");
        
        // 使用流式API创建分组柱状图
        Plots.of(800, 600)
            .bar(data, hue)
            .title("分组柱状图", "对比不同组别的数据")
            .xlabel("类别")
            .ylabel("数值")
            .show();
    }
}
```

### 3.2 多组线图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupLineChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
        List<String> hue = Arrays.asList("产品A", "产品A", "产品A", "产品A", "产品A",
                                        "产品B", "产品B", "产品B", "产品B", "产品B");
        
        // 使用流式API创建多组线图
        Plots.of(800, 600)
            .line(x, y, hue)
            .title("产品对比分析", "2024年各月产品销售对比")
            .xlabel("月份")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

### 3.3 直方图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;

public class HistogramExample {
    public static void main(String[] args) {
        // 生成示例数据
        double[] histData = new double[100];
        for (int i = 0; i < 100; i++) {
            histData[i] = (double) (Math.random() * 10 + 5); // 均值10，标准差约2.9
        }
        IVector<Double> histVector = IVector.of(histData);
        
        // 使用流式API创建直方图（带拟合线）
        Plots.of(800, 600)
            .hist(histVector, true)
            .title("数据分布直方图", "样本数据的正态分布拟合")
            .xlabel("数值区间")
            .ylabel("频次")
            .show();
    }
}
```

### 3.4 箱线图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class BoxPlotExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        List<String> labels = Arrays.asList("数据集");
        
        // 使用流式API创建箱线图
        Plots.of(800, 600)
            .boxplot(data, labels)
            .title("数据分布箱线图", "各指标的数据分布情况")
            .xlabel("指标")
            .ylabel("数值")
            .show();
    }
}
```

### 3.5 小提琴图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ViolinPlotExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        
        // 使用流式API创建小提琴图
        Plots.of(800, 600)
            .violinplot(data)
            .title("数据分布小提琴图", "展示数据的分布形状和统计特征")
            .xlabel("数值")
            .ylabel("密度")
            .show();
    }
}
```

### 3.6 多组小提琴图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MultiGroupViolinPlotExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                             2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
        List<String> labels = Arrays.asList("组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A",
                                           "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B");
        
        // 使用流式API创建多组小提琴图
        Plots.of(800, 600)
            .violinplot(data, labels)
            .title("多组数据分布对比", "不同组别的数据分布对比分析")
            .xlabel("组别")
            .ylabel("密度")
            .show();
    }
}
```

---

## 第四部分：高级应用

### 4.1 极坐标柱状图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarBarChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
        
        // 使用流式API创建极坐标柱状图
        Plots.of(600, 600)
            .polarBar(data, categories)
            .title("极坐标柱状图")
            .show();
    }
}
```

### 4.2 极坐标线图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarLineChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
        
        // 使用流式API创建极坐标线图
        Plots.of(600, 600)
            .polarLine(data, categories)
            .title("极坐标线图")
            .show();
    }
}
```

### 4.3 极坐标散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class PolarScatterChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
        
        // 使用流式API创建极坐标散点图
        Plots.of(600, 600)
            .polarScatter(data, categories)
            .title("极坐标散点图")
            .show();
    }
}
```

### 4.4 热力图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class HeatmapExample {
    public static void main(String[] args) {
        // 创建二维数据矩阵
        double[][] heatmapArray = {
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            {3, 4, 5, 6},
            {4, 5, 6, 7}
        };
        IMatrix<Double> data = Linalg.matrix(heatmapArray);
        List<String> xLabels = Arrays.asList("X轴1", "X轴2", "X轴3", "X轴4");
        List<String> yLabels = Arrays.asList("Y轴1", "Y轴2", "Y轴3", "Y轴4");
        
        // 使用流式API创建热力图
        Plots.of(800, 600)
            .heatmap(data, xLabels, yLabels)
            .title("相关性热力图", "各指标间的相关性分析")
            .show();
    }
}
```

### 4.5 雷达图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class RadarChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{80, 90, 70, 85, 95, 75});
        List<String> indicators = Arrays.asList("指标1", "指标2", "指标3", "指标4", "指标5", "指标6");
        
        // 使用流式API创建雷达图
        Plots.of(600, 600)
            .radar(data, indicators)
            .title("能力雷达图", "各项技能能力评估")
            .show();
    }
}
```

### 4.6 小提琴图流式API

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ViolinPlotFluentAPIExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
        
        // 使用流式API创建小提琴图
        Plots.of(800, 600)
            .violinplot(data)
            .title("数据分布分析", "小提琴图展示数据分布特征")
            .xlabel("数值")
            .ylabel("密度")
            .show();
    }
}
```

### 4.7 K线图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class CandlestickChartExample {
    public static void main(String[] args) {
        // 生成示例数据（开盘价, 收盘价, 最低价, 最高价）
        double[][] candlestickArray = {
            {100, 110, 95, 115},
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> candlestickData = Linalg.matrix(candlestickArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");
        
        // 使用流式API创建K线图
        Plots.of(1000, 600)
            .candlestick(candlestickData, dates)
            .title("股票价格K线图", "2024年1月股价走势")
            .xlabel("日期")
            .ylabel("价格（元）")
            .show();
    }
}
```

---

## 第五部分：专业应用

### 5.1 漏斗图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class FunnelChartExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> data = Linalg.vector(new double[]{100, 80, 60, 40, 20});
        List<String> labels = Arrays.asList("访问", "注册", "购买", "支付", "完成");
        
        // 使用流式API创建漏斗图
        Plots.of(800, 600)
            .funnel(data, labels)
            .title("用户转化漏斗", "从访问到购买的转化流程")
            .show();
    }
}
```

### 5.2 桑基图

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SankeyChartExample {
    public static void main(String[] args) {
        // 创建节点数据
        List<Map<String, Object>> nodes = new ArrayList<>();
        nodes.add(createNode("source1", "源1"));
        nodes.add(createNode("source2", "源2"));
        nodes.add(createNode("target1", "目标1"));
        nodes.add(createNode("target2", "目标2"));
        
        // 创建连接数据
        List<Map<String, Object>> links = new ArrayList<>();
        links.add(createLink("source1", "target1", 10));
        links.add(createLink("source1", "target2", 20));
        links.add(createLink("source2", "target1", 15));
        links.add(createLink("source2", "target2", 25));
        
        // 使用流式API创建桑基图
        Plots.of(1000, 600)
            .sankey(nodes, links)
            .title("数据流向图", "各系统间的数据流转情况")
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

### 5.3 旭日图

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class SunburstChartExample {
    public static void main(String[] args) {
        // 创建层次数据
        List<Map<String, Object>> sunburstData = new ArrayList<>();
        sunburstData.add(createSunburstNode("root", "根节点", 100));
        sunburstData.add(createSunburstNode("child1", "子节点1", 60, "root"));
        sunburstData.add(createSunburstNode("child2", "子节点2", 40, "root"));
        sunburstData.add(createSunburstNode("grandchild1", "孙节点1", 30, "child1"));
        sunburstData.add(createSunburstNode("grandchild2", "孙节点2", 30, "child1"));
        
        // 使用流式API创建旭日图
        Plots.of(800, 800)
            .sunburst(sunburstData)
            .title("组织架构图", "公司各部门人员分布")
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

### 5.4 主题河流图

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class ThemeRiverChartExample {
    public static void main(String[] args) {
        // 创建时间序列数据
        List<Map<String, Object>> themeRiverData = new ArrayList<>();
        themeRiverData.add(createThemeRiverNode("2024-01-01", "类别A", 10));
        themeRiverData.add(createThemeRiverNode("2024-01-01", "类别B", 20));
        themeRiverData.add(createThemeRiverNode("2024-01-02", "类别A", 15));
        themeRiverData.add(createThemeRiverNode("2024-01-02", "类别B", 25));
        
        List<String> categories = Arrays.asList("类别A", "类别B");
        
        // 使用流式API创建主题河流图
        Plots.of(1200, 600)
            .themeRiver(themeRiverData, categories)
            .title("新闻热度趋势", "各主题新闻的热度变化")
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

### 5.5 关系图

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class GraphChartExample {
    public static void main(String[] args) {
        // 创建节点数据
        List<Map<String, Object>> nodes = new ArrayList<>();
        nodes.add(createGraphNode("node1", "节点1"));
        nodes.add(createGraphNode("node2", "节点2"));
        nodes.add(createGraphNode("node3", "节点3"));
        
        // 创建连接数据
        List<Map<String, Object>> links = new ArrayList<>();
        links.add(createGraphLink("node1", "node2", 10));
        links.add(createGraphLink("node2", "node3", 15));
        links.add(createGraphLink("node1", "node3", 20));
        
        // 使用流式API创建关系图
        Plots.of(1000, 800)
            .graph(nodes, links)
            .title("社交网络图", "用户关系网络分析")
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

### 5.6 平行坐标图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class ParallelCoordinatesChartExample {
    public static void main(String[] args) {
        // 创建数据矩阵
        double[][] dataArray = {
            {1, 2, 3, 4},
            {2, 3, 4, 5},
            {3, 4, 5, 6},
            {4, 5, 6, 7}
        };
        IMatrix<Double> data = Linalg.matrix(dataArray);
        List<String> dimensions = Arrays.asList("维度1", "维度2", "维度3", "维度4");
        
        // 使用流式API创建平行坐标图
        Plots.of(1200, 600)
            .parallel(data, dimensions)
            .title("多维数据分布", "各维度数据的分布情况")
            .show();
    }
}
```

### 5.7 仪表盘

```java
import com.yishape.lab.math.plot.Plots;

public class GaugeChartExample {
    public static void main(String[] args) {
        // 设置参数
        double value = 75.5f;
        double max = 100.0f;
        double min = 0.0f;
        
        // 使用流式API创建仪表盘
        Plots.of(400, 400)
            .gauge(value, max, min)
            .title("系统性能监控", "CPU使用率实时监控")
            .show();
    }
}
```

### 5.8 综合小提琴图分析

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class ComprehensiveViolinAnalysisExample {
    public static void main(String[] args) {
        // 生成多组对比数据
        double[] groupA = new double[50];
        double[] groupB = new double[50];
        double[] groupC = new double[50];
        
        // 生成不同分布的数据
        for (int i = 0; i < 50; i++) {
            groupA[i] = (double) (Math.random() * 10 + 5); // 正态分布
            groupB[i] = (double) (Math.random() * 15 + 10); // 右偏分布
            groupC[i] = (double) (Math.random() * 8 + 8); // 左偏分布
        }
        
        // 合并数据
        double[] allData = new double[150];
        String[] allLabels = new String[150];
        
        System.arraycopy(groupA, 0, allData, 0, 50);
        System.arraycopy(groupB, 0, allData, 50, 50);
        System.arraycopy(groupC, 0, allData, 100, 50);
        
        Arrays.fill(allLabels, 0, 50, "组A");
        Arrays.fill(allLabels, 50, 100, "组B");
        Arrays.fill(allLabels, 100, 150, "组C");
        
        IVector<Double> data = IVector.of(allData);
        List<String> labels = Arrays.asList(allLabels);
        
        // 使用流式API创建多组小提琴图
        Plots.of(1000, 600)
            .violinplot(data, labels)
            .title("多组数据分布对比分析", "不同组别的数据分布特征对比")
            .xlabel("组别")
            .ylabel("数值密度")
            .show();
    }
}
```

### 5.9 树图示例

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class TreeChartExample {
    public static void main(String[] args) {
        // 创建树形数据
        List<Map<String, Object>> treeData = new ArrayList<>();
        treeData.add(createTreeNode("root", "根节点", 100));
        treeData.add(createTreeNode("child1", "子节点1", 60, "root"));
        treeData.add(createTreeNode("child2", "子节点2", 40, "root"));
        treeData.add(createTreeNode("grandchild1", "孙节点1", 30, "child1"));
        treeData.add(createTreeNode("grandchild2", "孙节点2", 30, "child1"));
        treeData.add(createTreeNode("grandchild3", "孙节点3", 20, "child2"));
        treeData.add(createTreeNode("grandchild4", "孙节点4", 20, "child2"));
        
        // 使用流式API创建树图
        Plots.of(1000, 800)
            .tree(treeData)
            .title("组织架构图", "公司各部门人员分布")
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

### 5.10 矩形树图示例

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class TreemapChartExample {
    public static void main(String[] args) {
        // 创建层次数据
        List<Map<String, Object>> treemapData = new ArrayList<>();
        treemapData.add(createTreemapNode("root", "总销售额", 1000));
        treemapData.add(createTreemapNode("region1", "华北区", 400, "root"));
        treemapData.add(createTreemapNode("region2", "华东区", 350, "root"));
        treemapData.add(createTreemapNode("region3", "华南区", 250, "root"));
        treemapData.add(createTreemapNode("product1", "产品A", 200, "region1"));
        treemapData.add(createTreemapNode("product2", "产品B", 200, "region1"));
        treemapData.add(createTreemapNode("product3", "产品C", 180, "region2"));
        treemapData.add(createTreemapNode("product4", "产品D", 170, "region2"));
        treemapData.add(createTreemapNode("product5", "产品E", 120, "region3"));
        treemapData.add(createTreemapNode("product6", "产品F", 130, "region3"));
        
        // 使用流式API创建矩形树图
        Plots.of(800, 600)
            .treemap(treemapData)
            .title("销售数据矩形树图", "各区域产品销售分布")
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

## 高级配置和自定义

### 自定义主题

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class CustomThemeExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // 使用流式API创建带自定义主题的图表
        Plots.of(800, 600, "dark")
            .line(x, y)
            .title("自定义主题图表", "使用深色主题")
            .xlabel("X轴")
            .ylabel("Y轴")
            .show();
    }
}
```

### 自定义坐标轴

> **警告**：默认 SVG 后端在 `setXticks` / `setYticks` 上抛出 `UnsupportedOperationException`（HEAD 实测）。下方可用替代是直接接受标签字符串的分类刻度 `bar(List<String>, IVector)` 重载——已编译（`javac` exit 0）并运行（`java` exit 0）。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class CustomAxisExample {
    public static void main(String[] args) {
        // 生成示例数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // AxisTicks + setXticks 的可用替代（SVG 后端对 setXticks/setYticks 抛出
        // UnsupportedOperationException）：改用
        // 直接接受标签字符串的分类刻度 bar 重载
        List<String> months = Arrays.asList("Jan", "Feb", "Mar", "Apr", "May");

        Plots.of(800, 600)
            .bar(months, y)
            .title("自定义坐标轴标签（分类刻度）")
            .xlabel("月份")
            .ylabel("销售额（万元）")
            .show();
    }
}
```

---

## 错误处理和性能优化

### 数据验证

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class DataValidationExample {
    public static void main(String[] args) {
        try {
            // 检查数据是否为空
            IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5});
            if (data.length() == 0) {
                throw new IllegalArgumentException("数据不能为空");
            }
            
            // 使用流式API绘制图表
            Plots.of(800, 600)
                .line(data)
                .show();
            
        } catch (IllegalArgumentException e) {
            System.err.println("数据验证错误: " + e.getMessage());
        } catch (Exception e) {
            System.err.println("创建图表时出错: " + e.getMessage());
        }
    }
}
```

### 大数据集处理

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.Plots;

public class LargeDatasetExample {
    public static void main(String[] args) {
        // 生成大数据集
        double[] dataArray = new double[10000];
        for (int i = 0; i < 10000; i++) {
            dataArray[i] = (double) Math.sin(i * 0.01) * 100 + (double) Math.random() * 10;
        }
        IVector<Double> data = IVector.of(dataArray);
        
        // 对于大数据集，考虑数据采样
        if (data.length() > 1000) {
            System.out.println("大数据集，建议进行数据采样");
        }
        
        // 使用流式API绘制图表
        Plots.of(1200, 800)
            .line(data)
            .title("大数据集示例", "包含10000个数据点")
            .xlabel("索引")
            .ylabel("数值")
            .show();
    }
}
```

---

## 第六部分：样式系统

### 6.1 StyleExpression 样式表达式示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class StyleExpressionExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        
        // 基础样式表达式
        Plots.of(800, 600)
            .line(x, y, "r-")  // 红色实线
            .title("红色实线")
            .show();
            
        Plots.of(800, 600)
            .line(x, y, "b--o")  // 蓝色虚线带圆圈
            .title("蓝色虚线带圆圈")
            .show();
            
        Plots.of(800, 600)
            .scatter(x, y, "ko")  // 黑色圆圈散点
            .title("黑色圆圈散点")
            .show();
            
        // 十六进制颜色
        Plots.of(800, 600)
            .line(x, y, "#FF5733-s")  // 十六进制颜色方形标记
            .title("十六进制颜色方形标记")
            .show();
            
        // C0-C9 颜色（matplotlib风格）
        Plots.of(800, 600)
            .line(x, y, "C0-")  // matplotlib第0个颜色
            .title("matplotlib C0 颜色")
            .show();
    }
}
```

### 6.2 StyleConverter 高级颜色操作示例

> **警告**：库中不存在 `StyleConverter`（HEAD 实测：符号命中 0）。下方基于 `ColorPalette` 的渐变 / 对比度 / 解析 / 对比色调用是可用替代——已编译（`javac` exit 0）并运行（`java` exit 0）。实测标准输出：`Color contrast: 6.85780607709786`、`Base color RGB: 52, 152, 219`、`Contrast color on base: #000000`。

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

        // 线性多段渐变（ColorPalette.generateAdvancedGradient）
        String[] gradient = ColorPalette.generateAdvancedGradient(
            "#FF6B6B", "#4ECDC4", 5, "linear");

        // 颜色对比度，始终 >= 1，越大对比越强
        double contrast = ColorPalette.calculateColorContrast("#FF6B6B", "#4ECDC4");
        System.out.println("颜色对比度：" + contrast);

        // 将命名/hex 颜色解析为 RGB 分量
        int[] rgb = ColorPalette.parseColorToRGB(baseColor);
        System.out.println("基色 RGB：" + rgb[0] + ", " + rgb[1] + ", " + rgb[2]);

        // 为基色挑选可读的前景色
        String onBase = ColorPalette.getContrastColor(baseColor);
        System.out.println("基色上的对比色：" + onBase);

        // 将渐变应用到多系列数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IPlot plot = Plots.of(800, 600);

        for (int i = 0; i < gradient.length; i++) {
            IVector<Double> y = Linalg.vector(new double[]{
                10 + i * 5, 20 + i * 3, 15 + i * 4, 30 + i * 2, 25 + i * 6
            });
            PlotStyle style = new PlotStyle().color(gradient[i]).lineWidth(2.0);
            plot.line(x, y, style);
        }

        plot.title("线性渐变系列").show();
    }
}
```

### 6.3 SeabornStyleMapper 分组映射示例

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
        // 创建映射器（调色板 / 线型 / 标记序列）
        SeabornStyleMapper mapper = new SeabornStyleMapper()
            .setHuePalette("viridis")
            .setStyleSequence(new String[]{"solid", "dashed", "dotted"})
            .setMarkerSequence(new String[]{"o", "s", "^", "v"});

        // 分组标签（每个数据点一个）
        List<String> groups = Arrays.asList(
            "组A", "组A", "组A", "组A", "组A",
            "组B", "组B", "组B", "组B", "组B");

        // 真实 API：createMapping(...) 然后 createStyle(mapping, hueValue, ...)
        SeabornStyleMapper.GroupStyleMapping mapping =
            mapper.createMapping(groups, null, null, null);
        PlotStyle styleA = mapper.createStyle(mapping, "组A", null, null, null);
        PlotStyle styleB = mapper.createStyle(mapping, "组B", null, null, null);

        // 创建分组图表——每组一条线
        IVector<Double> xA = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> yA = Linalg.vector(new double[]{10, 20, 15, 30, 25});
        IVector<Double> xB = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> yB = Linalg.vector(new double[]{15, 25, 20, 35, 30});

        IPlot plot = Plots.of(800, 600);
        plot.line(xA, yA, styleA);
        plot.line(xB, yB, styleB);

        plot.title("Seaborn 风格分组线图").show();
    }
}
```

### 6.4 UniversalStyleApplier 通用样式应用示例

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.Plots;

public class UniversalStyleApplierExample {
    public static void main(String[] args) {
        // 创建可复用样式（color、width、alpha）
        PlotStyle universalStyle = new PlotStyle()
            .color("#3498DB")
            .lineWidth(2.5)
            .alpha(0.8);

        // 应用到不同图表类型
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        // 同一样式实例可用于线图、散点图和柱状图
        Plots.of(800, 600).line(x, y, universalStyle).title("通用样式线图").show();
        Plots.of(800, 600).scatter(x, y, universalStyle).title("通用样式散点图").show();
        Plots.of(800, 600).bar(y, universalStyle).title("通用样式柱状图").show();
    }
}
```

### 6.5 ThemeManager 主题管理示例

> **警告**：`ThemeManager.recommendTheme(String, String, String)` 与 `ThemeManager.applyThemeToStyle(PlotStyle, String)` 在当前 HEAD **不存在**。本文档早稿曾调用这两个方法；`javac` 以 `cannot find symbol` 拒绝（2026-10-07 实测，2/2 失效调用形态）。请改用真实 API——`ThemeManager.getBuiltinThemeNames()`、`ThemeManager.getBuiltinTheme(String)`、`ThemeManager.createGradientTheme(...)` + `ThemeManager.registerCustomTheme(...)`，以及实例方法 `setTheme` / `getCurrentConfig` / `getColorPalette`。下方示例已实际编译（`javac` exit 0）并运行（`java` exit 0）；实测标准输出：`Built-in themes: [default, light, dark, academic, business, minimal, rainbow, vintage, futuristic, seaborn, colorblind]`、`Current theme: seaborn`、`Palette size: 10, first: #4878d0`。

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
        // 列出内置主题名（真实 API：ThemeManager.getBuiltinThemeNames）
        List<String> builtin = ThemeManager.getBuiltinThemeNames();
        System.out.println("内置主题：" + builtin);

        // 选取主题常量并读取其配置（真实 API：getBuiltinTheme）
        String themeName = ThemeManager.THEME_BUSINESS;
        Map<String, Object> config = ThemeManager.getBuiltinTheme(themeName);
        System.out.println("主题 '" + themeName + "' 的键：" + config.keySet());

        // 实例 API：setTheme / getCurrentConfig / getColorPalette
        ThemeManager manager = new ThemeManager(ThemeManager.THEME_SEABORN);
        System.out.println("当前主题：" + manager.getCurrentTheme());
        String[] palette = manager.getColorPalette();
        System.out.println("调色板大小：" + palette.length + "，首个：" + palette[0]);

        // 注册自定义渐变主题（真实 API：createGradientTheme + registerCustomTheme）
        ThemeManager.Theme custom = ThemeManager.createGradientTheme(
            "sunset", "#FF6B6B", "#4ECDC4", "#FFFFFF");
        ThemeManager.registerCustomTheme("sunset", custom);

        // 生成示例 OHLC 金融数据
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [开盘, 收盘, 最低, 最高]
            {110, 120, 105, 125},
            {120, 115, 110, 130},
            {115, 125, 110, 135},
            {125, 130, 120, 140}
        };
        IMatrix<Double> ohlcData = Linalg.matrix(ohlcArray);
        List<String> dates = Arrays.asList("2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05");

        // 主题化 K 线图（主题字符串传给 Plots.of）
        Plots.of(1000, 600, themeName)
            .candlestick(ohlcData, dates)
            .title("主题K线图", "商务主题")
            .xlabel("日期")
            .ylabel("价格（元）")
            .show();

        // 取自主题调色板的样式常量，应用到线图
        PlotStyle themedStyle = new PlotStyle()
            .color(palette[0])
            .lineWidth(2.0);

        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        Plots.of(800, 600, ThemeManager.THEME_SEABORN)
            .line(x, y, themedStyle)
            .title("主题样式融合示例")
            .show();
    }
}
```

---

## 第七部分：高级应用场景

### 7.1 金融数据分析

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class FinancialDataAnalysisExample {
    public static void main(String[] args) {
        // 生成股票价格数据
        double[][] ohlcArray = {
            {100, 110, 95, 115},   // [开盘, 收盘, 最低, 最高]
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
        
        // 创建K线图
        Plots.of(1200, 600, "dark")
            .candlestick(ohlcData, dates)
            .title("股票价格K线图", "2024年1月股价走势分析")
            .xlabel("日期")
            .ylabel("价格（元）")
            .show();
        
        // 创建成交量柱状图
        IVector<Double> volume = Linalg.vector(new double[]{1000, 1200, 800, 1500, 1100, 1300, 900, 1400});
        Plots.of(1200, 300, "dark")
            .bar(volume)
            .title("成交量分析", "对应日期的交易量")
            .xlabel("日期")
            .ylabel("成交量（手）")
            .show();
    }
}
```

### 7.2 科学实验数据可视化

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;

public class ScientificDataVisualizationExample {
    public static void main(String[] args) {
        // 生成实验数据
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
        
        // 创建多子图布局
        IPlot plot = Plots.of(1200, 800);
        
        // 温度曲线
        plot.line(timeVec, tempVec, "r-")
            .title("实验数据监控", "温度、压力、浓度随时间变化")
            .xlabel("时间（小时）")
            .ylabel("温度（°C）");
        
        // 压力曲线
        plot.line(timeVec, pressVec, "b--")
            .ylabel("压力（atm）");
        
        // 浓度散点图
        plot.scatter(timeVec, concVec, "go")
            .ylabel("浓度（mol/L）");
        
        plot.show();
    }
}
```

### 7.3 商业智能仪表板

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BusinessIntelligenceDashboardExample {
    public static void main(String[] args) {
        // 销售数据
        IVector<Double> salesData = Linalg.vector(new double[]{120, 135, 148, 162, 175, 189, 203, 218, 234, 251, 268, 285});

        // 创建销售趋势图
        Plots.of(1000, 400)
            .line(salesData, "b-o")
            .title("年度销售趋势", "2024年各月销售数据")
            .xlabel("月份")
            .ylabel("销售额（万元）")
            .show();
        
        // 产品分布饼图
        IVector<Double> productData = Linalg.vector(new double[]{35, 25, 20, 15, 5});
        Plots.of(600, 400)
            .pie(productData)
            .title("产品市场份额", "各产品线销售占比")
            .show();
        
        // 区域对比柱状图
        IVector<Double> regionData = Linalg.vector(new double[]{180, 220, 195, 250, 210});
        Plots.of(800, 400)
            .bar(regionData)
            .title("区域销售对比", "各区域销售业绩")
            .xlabel("区域")
            .ylabel("销售额（万元）")
            .show();
        
        // 性能指标仪表盘
        Plots.of(400, 400)
            .gauge(85.5, 100.0, 0.0)
            .title("客户满意度", "当前满意度指标")
            .show();
    }
}
```

### 7.4 机器学习模型可视化

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;
import java.util.List;

public class MachineLearningVisualizationExample {
    public static void main(String[] args) {
        // 生成分类数据
        double[] x1 = new double[200];
        double[] x2 = new double[200];
        String[] labels = new String[200];
        
        for (int i = 0; i < 200; i++) {
            if (i < 100) {
                x1[i] = Math.random() * 2 + 1;
                x2[i] = Math.random() * 2 + 1;
                labels[i] = "类别A";
            } else {
                x1[i] = Math.random() * 2 + 3;
                x2[i] = Math.random() * 2 + 3;
                labels[i] = "类别B";
            }
        }
        
        IVector<Double> x1Vec = Linalg.vector(x1);
        IVector<Double> x2Vec = Linalg.vector(x2);
        List<String> labelList = Arrays.asList(labels);
        
        // 创建分类散点图
        Plots.of(800, 600)
            .scatter(x1Vec, x2Vec, labelList)
            .title("分类数据分布", "二分类数据集可视化")
            .xlabel("特征1")
            .ylabel("特征2")
            .show();
        
        // 生成模型性能数据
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
        
        // 创建训练过程图
        IPlot plot = Plots.of(1000, 600);
        plot.line(epochsVec, trainLossVec, "r-")
            .title("模型训练过程", "损失函数和准确率变化")
            .xlabel("训练轮次")
            .ylabel("损失值");
        
        plot.line(epochsVec, valLossVec, "b--")
            .ylabel("损失值");
        
        plot.line(epochsVec, accuracyVec, "g:")
            .ylabel("准确率");
        
        plot.show();
    }
}
```

---

## 第八部分：扩展二维图表

本节 API 均来自 `IPlot`。

### 8.1 面积图与阶梯图

#### 面积图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class AreaChartExample {
    public static void main(String[] args) {
        // 生成时间序列数据
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        IVector<Double> y = Linalg.vector(new double[]{10, 25, 18, 35, 28, 42, 38, 55, 48, 62});
        
        // 面积图 - 折线下方填充
        Plots.of(800, 600)
            .area(x, y)
            .title("累计销售趋势")
            .xlabel("月份")
            .ylabel("销售额")
            .saveAsHtml("area_chart.html");
    }
}
```

#### 阶梯图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class StepChartExample {
    public static void main(String[] args) {
        // 阶梯数据（如价格变动、状态切换）
        IVector<Double> x = Linalg.vector(new double[]{0, 1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 10, 15, 15, 12, 12});
        
        // 阶梯图 - 先水平后垂直变化
        Plots.of(800, 600)
            .step(x, y)
            .title("阶梯变化（步进后）")
            .saveAsHtml("step_chart.html");
    }
}
```

### 8.2 高级柱状图

#### 水平柱状图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class HorizontalBarExample {
    public static void main(String[] args) {
        List<String> categories = List.of("产品A", "产品B", "产品C", "产品D", "产品E");
        IVector<Double> values = Linalg.vector(new double[]{450, 380, 320, 290, 210});
        
        // 水平柱状图 - 类别在Y轴
        Plots.of(800, 600)
            .barh(categories, values)
            .title("产品销售对比（水平）")
            .saveAsHtml("barh_chart.html");
    }
}
```

#### 堆叠柱状图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class StackedBarExample {
    public static void main(String[] args) {
        List<String> quarters = List.of("Q1", "Q2", "Q3", "Q4");
        
        // 每个季度的多层数据
        double[][] data = {
            {120, 150, 180, 200},  // 线上销售
            {80, 90, 100, 110}     // 线下销售
        };
        IMatrix<Double> values = Linalg.matrix(data);
        List<String> layers = List.of("线上", "线下");
        
        Plots.of(800, 600)
            .barStacked(quarters, values, layers)
            .title("各渠道季度销售（堆叠）")
            .saveAsHtml("stacked_bar.html");
    }
}
```

### 8.3 高级散点图

#### 气泡散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class BubbleScatterExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{10, 20, 30, 40, 50});
        IVector<Double> y = Linalg.vector(new double[]{15, 25, 35, 45, 55});
        
        // 第三维度：气泡大小
        IVector<Double> sizes = Linalg.vector(new double[]{100, 200, 300, 400, 500});
        
        Plots.of(800, 600)
            .scatter(x, y, sizes)
            .title("气泡图（大小 = 市场份额）")
            .saveAsHtml("bubble_scatter.html");
    }
}
```

#### 带回归线的散点图

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class RegressionPlotExample {
    public static void main(String[] args) {
        // 生成相关数据
        java.util.Random rand = new java.util.Random(42);
        int n = 50;
        double[] xData = new double[n];
        double[] yData = new double[n];
        
        for (int i = 0; i < n; i++) {
            xData[i] = i;
            yData[i] = 2 * i + 10 + rand.nextGaussian() * 5;
        }
        
        // 散点 + 回归线（无置信带）
        Plots.of(800, 600)
            .regplot(Linalg.vector(xData), Linalg.vector(yData))
            .title("线性回归 (y = 2x + 10)")
            .saveAsHtml("regplot_basic.html");
            
        // 带置信带的回归图
        Plots.of(800, 600)
            .regplot(Linalg.vector(xData), Linalg.vector(yData), true)  // true = 显示置信带
            .title("带置信带的线性回归")
            .saveAsHtml("regplot_confidence.html");
    }
}
```

#### 误差棒图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class ErrorBarExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 15, 13, 18, 16});
        
        // 误差值
        IVector<Double> errors = Linalg.vector(new double[]{1.5, 2.0, 1.8, 2.2, 1.6});
        
        Plots.of(800, 600)
            .errorbar(x, y, errors)
            .title("带误差棒的测量值")
            .saveAsHtml("errorbar_chart.html");
    }
}
```

### 8.4 统计分布图表

#### 核密度估计图

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class KdePlotExample {
    public static void main(String[] args) {
        // 生成双峰分布数据
        java.util.Random rand = new java.util.Random(42);
        double[] data = new double[1000];
        for (int i = 0; i < 1000; i++) {
            data[i] = rand.nextBoolean() ? rand.nextGaussian() * 2 + 5 : rand.nextGaussian() * 2 + 10;
        }
        
        Plots.of(800, 600)
            .kdeplot(Linalg.vector(data))  // 默认256网格点，自动带宽
            .title("KDE：双峰分布")
            .saveAsHtml("kde_chart.html");
            
        // 自定义参数
        Plots.of(800, 600)
            .kdeplot(Linalg.vector(data), 512, 0.5)  // 512网格点，带宽0.5
            .title("KDE：自定义参数")
            .saveAsHtml("kde_custom.html");
    }
}
```

#### QQ图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class QqPlotExample {
    public static void main(String[] args) {
        // 生成正态分布数据
        IVector<Double> normalData = Linalg.randn(200);
        
        // QQ图 - 验证数据是否符合正态分布
        Plots.of(800, 600)
            .qqplot(normalData)
            .title("QQ 图：正态分布检验")
            .saveAsHtml("qqplot_normal.html");
    }
}
```

### 8.5 多变量分析图表

#### 成对关系图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;
import java.util.Random;
import com.yishape.lab.math.plot.PairplotDiagonal;

public class PairPlotExample {
    public static void main(String[] args) {
        // 生成多变量数据（模拟鸢尾花数据集风格）
        java.util.Random rand = new java.util.Random(42);
        int n = 150;
        double[][] data = new double[n][4];
        
        for (int i = 0; i < n; i++) {
            data[i][0] = 5 + rand.nextGaussian();   // 萼片长
            data[i][1] = 3 + rand.nextGaussian() * 0.5;   // 萼片宽
            data[i][2] = 4 + rand.nextGaussian() * 0.7;   // 花瓣长
            data[i][3] = 1.5 + rand.nextGaussian() * 0.3;   // 花瓣宽
        }
        IMatrix<Double> matrix = Linalg.matrix(data);
        List<String> columns = List.of("萼片长", "萼片宽", "花瓣长", "花瓣宽");
        
        // 成对关系图 - 对角线使用KDE
        Plots.of(1000, 1000)
            .pairplot(matrix, columns, PairplotDiagonal.KDE)
            .title("成对关系图：类鸢尾花数据")
            .saveAsHtml("pairplot_kde.html");
            
        // 对角线使用直方图
        Plots.of(1000, 1000)
            .pairplot(matrix, columns, PairplotDiagonal.HIST)
            .title("成对关系图：对角直方图")
            .saveAsHtml("pairplot_hist.html");
    }
}
```

#### 联合分布图

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;
import com.yishape.lab.math.plot.JointplotMarginal;

public class JointPlotExample {
    public static void main(String[] args) {
        // 生成相关数据
        java.util.Random rand = new java.util.Random(42);
        int n = 300;
        double[] x = new double[n];
        double[] y = new double[n];
        
        for (int i = 0; i < n; i++) {
            x[i] = rand.nextGaussian();
            y[i] = x[i] * 0.8 + rand.nextGaussian() * 0.5;
        }
        
        // 联合分布图 - 边缘使用KDE
        Plots.of(800, 800)
            .jointplot(Linalg.vector(x), Linalg.vector(y), JointplotMarginal.KDE)
            .title("Joint Plot: X轴 vs Y轴 (KDE Marginals)")
            .saveAsHtml("jointplot_kde.html");
            
        // 边缘使用直方图
        Plots.of(800, 800)
            .jointplot(Linalg.vector(x), Linalg.vector(y), JointplotMarginal.HIST)
            .title("Joint Plot: X轴 vs Y轴 (Histogram Marginals)")
            .saveAsHtml("jointplot_hist.html");
    }
}
```

### 8.6 组合图表

#### 双Y轴图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class DualYAxisExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
        
        // 左Y轴数据（温度）
        IVector<Double> temperature = Linalg.vector(new double[]{22, 24, 26, 28, 30, 32, 31, 29, 27, 25});
        
        // 右Y轴数据（湿度）- 不同数量级
        IVector<Double> humidity = Linalg.vector(new double[]{45, 50, 55, 60, 65, 70, 68, 62, 58, 52});
        
        Plots.of(900, 600)
            .lineWithSecondaryY(x, temperature, humidity)
            .ylabel("温度（°C）")      // 左Y轴标签
            .y2label("湿度（%）")          // 右Y轴标签
            .title("Temperature vs Humidity (Dual Y-Axis)")
            .saveAsHtml("dual_y_axis.html");
    }
}
```

#### 子图网格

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
        
        // 创建2x2子图网格
        Plots.subplots(2, 2)
            .title("2x2 子图网格")
            // 第一个子图 (0,0)
            .subplot(0, 0)
            .line(x, y1)
            .title("sin(x)")
            // 第二个子图 (0,1)
            .subplot(0, 1)
            .line(x, y2)
            .title("cos(x)")
            // 第三个子图 (1,0)
            .subplot(1, 0)
            .line(x, y3)
            .title("sin(x)*cos(x)")
            // 第四个子图 (1,1)
            .subplot(1, 1)
            .line(x, y4)
            .title("sin(x)+cos(x)")
            .saveAsHtml("subplots_2x2.html");
    }
}
```

---

## 第九部分：三维数据可视化

> **警告**：`Plots.of3d(...)` 需要可选构件 `yishape-plot-ext`（JavaFx 与 ECharts GL 两个 3D provider 都在其中）。缺少该构件时，本文档全部 17 个 3D 示例都会抛出 `PlotException: Plot backend JavaFx requires optional library yishape-plot-ext`（实测）。下方示例已针对真实 `I3dPlot` API （`scatter3d` / `surface3d` / `saveAsHtml` / `title(String, String)`）编译；运行前请将 `yishape-plot-ext` 加入 classpath。

### 9.1 3D图表基础入门

#### 3D后端选择与切换

> **警告**：缺少可选构件 `yishape-plot-ext` 时，`Plots.ofEcharts(...)` 与 `Plots.ofJavaFx(...)` 会抛出异常（HEAD 实测）。内置 SVG 后端请用 `Plots.of()` 或 `Plots.ofSvg()`；`Plots.of3d(...)` 同样需要 plot-ext。

> **注意**：`.show()` 会打开交互窗口，需要显示器。无头 / CI 环境请改用 `saveAsSvg(...)` 或 `saveAsPng(...)`——本文档的快速上手与验证运行均使用 `saveAsSvg`。

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotProvider;
import com.yishape.lab.math.plot.Plots;

public class BackendSelectionExample {
    public static void main(String[] args) {
        // 2D：默认后端是 SVG（PlotProvider.Svg），始终可用
        Plots.setProvider(PlotProvider.Svg);
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
        IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});

        IPlot svgPlot = Plots.of(800, 600)
            .line(x, y)
            .title("SVG 后端（内置）");
        svgPlot.saveAsSvg("backend_svg.svg");

        // 显式 SVG 工厂（等价于默认 provider 的 Plots.of()）
        Plots.ofSvg(800, 600)
            .line(x, y)
            .title("ofSvg() 工厂")
            .saveAsSvg("backend_ofsvg.svg");

        // 3D：Plots.setProvider3d(JavaFx | EchartsGL) 可选后端，但两者都
        // 3D provider 都位于可选构件 yishape-plot-ext。缺少该构件时，
        // Plots.of3d(...) 会抛出 PlotException（"Plot backend ... requires optional
        // library yishape-plot-ext"）。请先将 yishape-plot-ext 加入 classpath，再
        // 调用 of3d()。
        //
        // Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
        // I3dPlot desktopPlot = Plots.of3d(800, 600);
    }
}
```

#### 基础3D散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Basic3DScatterExample {
    public static void main(String[] args) {
        // 生成3D高斯分布数据
        IVector<Double> x = Linalg.randn(200);
        IVector<Double> y = Linalg.randn(200);
        IVector<Double> z = Linalg.randn(200);
        
        // ECharts GL后端：生成可交互的Web图表
        Plots.of3d(800, 600, "dark")
            .scatter3d(x, y, z)
            .title("3D 高斯点云")
            .xlabel("X轴")
            .ylabel("Y轴")
            .zlabel("Z轴")
            .saveAsHtml("3d_scatter.html");

        System.out.println("已生成可交互3D图表: 3d_scatter.html");
    }
}
```

#### 带分组的3D散点图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;
import java.util.stream.IntStream;

public class Grouped3DScatterExample {
    public static void main(String[] args) {
        // 生成螺旋数据
        int n = 150;
        IVector<Double> t = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> i * 0.1).toArray());
        IVector<Double> x = t.map(v -> v * Math.cos(v));
        IVector<Double> y = t.map(v -> v * Math.sin(v));
        IVector<Double> z = t.map(v -> v);
        
        // 创建分组标签
        List<String> hue = IntStream.range(0, n)
            .mapToObj(i -> "分段" + (i / 50))
            .toList();
        
        Plots.of3d(900, 700)
            .scatter3d(x, y, z, hue)
            .title("带分组的 3D 螺旋", "按分段着色")
            .saveAsHtml("3d_spiral.html");
    }
}
```

#### 3D气泡图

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
        
        // 第四维度：气泡大小
        IVector<Double> sizes = Linalg.vector(IntStream.range(0, n)
            .mapToDouble(i -> 20 + i * 2).toArray());
        
        Plots.of3d(800, 600)
            .scatterBubble3d(x, y, z, sizes)
            .title("3D 气泡图")
            .saveAsHtml("3d_bubble.html");
    }
}
```

### 9.2 3D曲面与地形

#### 3D曲面图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Surface3DExample {
    public static void main(String[] args) {
        // 创建网格数据
        int nx = 30, ny = 25;
        IVector<Double> x = Linalg.vector(IntStream.range(0, nx)
            .mapToDouble(i -> i * 0.2).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, ny)
            .mapToDouble(j -> j * 0.2).toArray());
        
        // 计算Z值：z = sin(2x) * cos(2y)
        double[][] zd = new double[nx][ny];
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                zd[i][j] = Math.sin(x.get(i) * 2) * Math.cos(y.get(j) * 2);
            }
        }
        IMatrix<Double> z = Linalg.matrix(zd);
        
        // 基础曲面图
        Plots.of3d(900, 700, "dark")
            .surface3d(x, y, z)
            .title("3D 曲面：z = sin(2x) * cos(2y)")
            .saveAsHtml("surface_basic.html");
            
        // 带底部等高线的曲面图
        Plots.of3d(900, 700, "dark")
            .surface3d(x, y, z, true)  // true = 显示底部等高线
            .title("带等高线的 3D 曲面")
            .saveAsHtml("surface_contour.html");
    }
}
```

#### 3D等高线图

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
        
        // 创建山峰数据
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
            .title("3D 等高线")
            .saveAsHtml("contour3d.html");
    }
}
```

#### 3D地形图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.stream.IntStream;

public class Terrain3DExample {
    public static void main(String[] args) {
        // 创建DEM-like地形数据
        int nx = 40, ny = 35;
        IVector<Double> x = Linalg.vector(IntStream.range(0, nx)
            .mapToDouble(i -> i * 0.5).toArray());
        IVector<Double> y = Linalg.vector(IntStream.range(0, ny)
            .mapToDouble(j -> j * 0.5).toArray());
        
        double[][] elevation = new double[nx][ny];
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                // 复合噪声模拟地形
                double e = Math.sin(i * 0.3) * Math.cos(j * 0.2) * 5
                    + Math.sin(i * 0.1 + j * 0.1) * 10
                    + Math.random() * 2;
                elevation[i][j] = e;
            }
        }
        IMatrix<Double> z = Linalg.matrix(elevation);
        
        Plots.of3d(1000, 800, "dark")
            .terrain3d(x, y, z)
            .title("3D 地形 / DEM 可视化")
            .saveAsHtml("terrain3d.html");
    }
}
```

### 9.3 3D柱状图与统计图表

#### 3D柱状图（多种柱体形状）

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
        
        // BOX柱体（长方体，默认）
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.BOX)
            .title("3D Bar Chart - BOX Style")
            .saveAsHtml("bar3d_box.html");
            
        // CYLINDER柱体（圆柱体）
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.CYLINDER)
            .title("3D Bar Chart - CYLINDER Style")
            .saveAsHtml("bar3d_cylinder.html");
            
        // CONE柱体（圆锥体）
        Plots.of3d(800, 600)
            .bar3d(categories, values, I3dPlot.BarExtrusion3D.CONE)
            .title("3D 柱状图 - CONE 柱体")
            .saveAsHtml("bar3d_cone.html");
    }
}
```

#### 分组3D柱状图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.I3dPlot;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class GroupedBar3DExample {
    public static void main(String[] args) {
        // 创建分组数据
        List<String> quarters = List.of("Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4");
        IVector<Double> sales = Linalg.vector(new double[]{
            100, 120,  // Q1: 东部, 西部
            110, 140,  // Q2: 东部, 西部
            130, 150,  // Q3: 东部, 西部
            160, 180   // Q4: 东部, 西部
        });
        List<String> regions = List.of("东部", "西部", "东部", "西部", 
                                        "东部", "西部", "东部", "西部");
        
        Plots.of3d(900, 700)
            .bar3d(quarters, sales, regions, I3dPlot.BarExtrusion3D.BOX)
            .title("各区域季度销售（3D）")
            .saveAsHtml("bar3d_grouped.html");
    }
}
```

#### 3D直方图

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Random;

public class Histogram3DExample {
    public static void main(String[] args) {
        // 生成二维相关数据
        java.util.Random rand = new java.util.Random(42);
        int n = 2000;
        double[] xData = new double[n];
        double[] yData = new double[n];
        
        for (int i = 0; i < n; i++) {
            double x = rand.nextGaussian();
            xData[i] = x;
            yData[i] = 0.6 * x + 0.4 * rand.nextGaussian();  // 相关性
        }
        
        IVector<Double> x = Linalg.vector(xData);
        IVector<Double> y = Linalg.vector(yData);
        
        Plots.of3d(800, 600)
            .hist3d(x, y, 15, 12)  // 15x12 个分箱
            .title("3D 联合直方图")
            .saveAsHtml("hist3d.html");
    }
}
```

### 9.4 3D场数据可视化

#### 3D向量场

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class VectorField3DExample {
    public static void main(String[] args) {
        // 创建网格采样点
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
                    // 定义向量场：v = [sin(y), -cos(x), 0.15]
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
            .title("3D 向量场")
            .saveAsHtml("vectorfield3d.html");
    }
}
```

#### 3D流线图

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Streamlines3DExample {
    public static void main(String[] args) {
        // 使用与向量场相同的网格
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
                    // 旋转向量场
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
            .title("3D 流线")
            .saveAsHtml("streamlines3d.html");
    }
}
```

### 9.5 3D高级图表

#### 3D关系图（网络图）

```java
import com.yishape.lab.math.plot.Plots;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class Graph3DExample {
    public static void main(String[] args) {
        // 定义节点
        List<Map<String, Object>> nodes = new ArrayList<>();
        for (int i = 0; i < 8; i++) {
            Map<String, Object> node = new HashMap<>();
            node.put("x", (i % 4) * 2.0);  // X坐标
            node.put("y", (i / 4) * 2.0);  // Y坐标
            node.put("z", (i % 2) * 1.0);  // Z坐标
            node.put("name", "节点" + i);
            nodes.add(node);
        }
        
        // 定义连接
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
            .title("3D 网络图")
            .saveAsHtml("graph3d.html");
    }
}
```

#### 3D雷达图

```java
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.List;

public class Radar3DExample {
    public static void main(String[] args) {
        // 两组产品的多维指标对比
        double[][] data = {
            {0.8, 0.6, 0.9, 0.7},  // 产品A
            {0.5, 0.8, 0.4, 0.85}  // 产品B
        };
        IMatrix<Double> matrix = Linalg.matrix(data);
        List<String> indicators = List.of("性能", "价格", "质量", "UX");
        List<String> products = List.of("产品A", "产品B");
        
        Plots.of3d(800, 600)
            .radar3d(matrix, indicators, products)
            .title("产品对比（3D 雷达）")
            .saveAsHtml("radar3d.html");
    }
}
```

### 9.6 3D性能优化与大数据

#### 大数据量自动降采样

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class LargeData3DExample {
    public static void main(String[] args) {
        // 生成10000个数据点
        IVector<Double> x = Linalg.randn(10000);
        IVector<Double> y = Linalg.randn(10000);
        IVector<Double> z = Linalg.randn(10000);
        
        // 当数据量超过2000时，自动启用降采样
        Plots.of3d(800, 600)
            .scatter3d(x, y, z)
            .title("Large Dataset: 10,000 个点 (Auto-sampled to ~5,000)")
            .saveAsHtml("large_data_3d.html");
            
        // 查看降采样提示
    }
}
```

#### 使用LOD级别控制细节

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;
import java.util.Arrays;

public class LOD3DExample {
    public static void main(String[] args) {
        // 准备大规模 3D 点云
        int n = 5000;
        double[][] data = new double[n][3];
        for (int i = 0; i < n; i++) {
            data[i] = new double[]{
                Math.random() * 100,
                Math.random() * 100,
                Math.random() * 100
            };
        }

        // 手动 LOD 采样：每隔 k 个点取一个（中等细节）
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
        System.out.println("原始：" + n + " 个点");
        System.out.println("采样后：" + idx + " 个点（stride=" + stride + ")");

        // 在 3D 散点图中使用采样后的数据
        IVector<Double> x = Linalg.vector(Arrays.copyOf(sx, idx));
        IVector<Double> y = Linalg.vector(Arrays.copyOf(sy, idx));
        IVector<Double> z = Linalg.vector(Arrays.copyOf(sz, idx));
        Plots.of3d(800, 600)
            .scatter3d(x, y, z)
            .title("LOD 采样 3D 散点图", "stride=" + stride)
            .saveAsHtml("lod3d_sampled.html");
    }
}
```

### 9.7 3D图表主题与样式

#### 3D主题应用

```java
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Plots;

public class Theme3DExample {
    public static void main(String[] args) {
        IVector<Double> x = Linalg.randn(100);
        IVector<Double> y = Linalg.randn(100);
        IVector<Double> z = Linalg.randn(100);
        
        // 深色主题
        Plots.of3d(800, 600, "dark")
            .scatter3d(x, y, z)
            .title("深色主题 3D")
            .saveAsHtml("3d_dark.html");
            
        // 未来风格主题
        Plots.of3d(800, 600, "futuristic")
            .scatter3d(x, y, z)
            .title("未来风格主题 3D")
            .saveAsHtml("3d_futuristic.html");
            
        // 学术风格主题
        Plots.of3d(800, 600, "academic")
            .scatter3d(x, y, z)
            .title("学术风格主题 3D")
            .saveAsHtml("3d_academic.html");
    }
}
```

**数据可视化示例** - 让数据可视化更简单！

---

## 总结

本文档按照从简单到复杂的顺序，系统性地介绍了数据可视化包的各种功能。通过循序渐进的学习，您可以：

- **掌握基础**：从最简单的图表开始，逐步建立可视化基础
- **应用实践**：通过实际案例学习不同图表的使用场景
- **进阶提升**：掌握高级功能和专业应用，包括小提琴图等统计图表
- **灵活运用**：根据实际需求选择合适的可视化方案
- **数据分析**：掌握数据分布分析和统计可视化方法
- **样式定制**：学会使用完整的样式系统进行图表美化
- **主题管理**：掌握内置主题常量、`getBuiltinTheme` 查询、自定义主题注册与调色板应用

---

## 学习路径建议

### 初学者路径

1. 从第一部分开始，掌握基本的图表创建
2. 理解数据结构和基本配置
3. 练习简单的数据可视化

### 中级用户路径

1. 掌握多组数据对比和分组图表
2. 学习数据分布分析方法
3. 理解不同图表类型的适用场景
4. 掌握箱线图和小提琴图的使用
5. 学习统计图表的应用

### 高级用户路径

1. 掌握复杂图表和特殊可视化
2. 学习自定义配置和主题
3. 理解性能优化和错误处理

### 专业用户路径

1. 掌握所有图表类型和高级功能
2. 能够根据业务需求选择合适的可视化方案
3. 能够处理复杂的数据分析和可视化任务

---

## 相关文档

- [Visualization-Plotting](../Visualization-Plotting.md) — `Plots` 门面主题指南
- [plot-gallery](../plot-gallery.md) — 各类图表渲染画廊
- [Time-Series-Examples](Time-Series-Examples.md) — 时间序列分析示例
