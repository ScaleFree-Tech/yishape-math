# 数据可视化

[English](../en/Visualization-Plotting.md) | **简体中文**

通过 **`Plots`** 门面绘制图表——在 SVG、JavaFX 或 ECharts 后端上绘制二维/三维系列，并可导出 SVG / HTML / PNG / PDF 和 JSON。

## 目录

- [概述](#概述)
- [文档导航](#文档导航)
- [快速上手](#快速上手)
- [核心类](#核心类)
  - [绘图后端](#绘图后端)
  - [Plots 绘图工厂类](#plots-绘图工厂类)
  - [IPlot 接口](#iplot-接口)
  - [AxisTicks 类](#axisticks-类)
  - [PlotException 类](#plotexception-类)
- [主要实现类](#主要实现类)
- [3D数据可视化](#3d数据可视化)
- [基础图表](#基础图表)
  - [线图](#线图)
  - [散点图](#散点图)
  - [饼图](#饼图)
  - [柱状图](#柱状图)
  - [直方图](#直方图)
- [极坐标图表](#极坐标图表)
- [统计图表](#统计图表)
  - [箱线图](#箱线图)
  - [小提琴图](#小提琴图)
  - [K线图（蜡烛图）](#k线图蜡烛图)
- [特殊图表](#特殊图表)
- [增强图表](#增强图表)
  - [热力图](#热力图)
  - [雷达图](#雷达图)
  - [仪表盘](#仪表盘)
- [图表配置](#图表配置)
- [输出和保存](#输出和保存)
- [样式系统](#样式系统)
- [性能特性](#性能特性)
- [最佳实践](#最佳实践)
- [注意事项](#注意事项)
- [扩展性](#扩展性)
- [应用场景](#应用场景)
- [示例](#示例)
- [相关文档](#相关文档)

## 概述

数据可视化包提供了强大的图表绘制功能，支持多种图表类型，包括基础图表、极坐标图表、统计图表和特殊图表。**二维**绘图可在 **JavaFX**、**ECharts** 与 **矢量 SVG** 三种后端之间按场景选用（详见下文「绘图后端」）。该包为数学计算和数据分析提供了直观的可视化支持，能够将复杂的数值数据转换为易于理解的图形表示。

## 文档导航

以下按阅读顺序整理了本页内容。**完整签名以源码为准**：[IPlot.java](../../src/main/java/com/yishape/lab/math/plot/IPlot.java)、[I3dPlot.java](../../src/main/java/com/yishape/lab/math/plot/I3dPlot.java)、[Plots.java](../../src/main/java/com/yishape/lab/math/plot/Plots.java)。可运行范例见 **[Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md)**。

| 小节 | 内容 |
|------|------|
| 快速上手 | 最小示例与 `Plots` 工厂 |
| 核心类 | 后端（JavaFX / ECharts / SVG）、`IPlot` 方法索引、`AxisTicks`、`PlotException` |
| 主要实现类–三维数据可视化 | 四个实现类 + `I3dPlot` 能力与对比 |
| 基础图表–增强图表 | 分类型图解与示例 |
| 图表配置–输出–样式系统 | 轴、刻度、导出、`PlotStyle`、调色板、主题 |

## 快速上手

用 **`Plots.of(宽, 高)`** 创建画布，绘制系列，然后导出。
下面的完整类是最短的可用路径：使用内置 SVG 后端（零额外依赖），且不调用
`show()`，可安全用于无图形界面环境。

```java
import com.yishape.lab.math.linalg.IDoubleVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.Plots;

public class PlotQuickStart {
    public static void main(String[] args) {
        // 示例数据：区间 [0, 10] 上的正弦波
        IDoubleVector x = Linalg.linspace(0.0, 10.0, 100);
        IDoubleVector y = x.map(v -> Math.sin(v));

        // 创建 800x600 画布（默认 SVG 后端）并绘制线图
        IPlot plot = Plots.of(800, 600)
                .title("正弦波")
                .xlabel("x")
                .ylabel("sin(x)")
                .line(x, y);

        // 导出 SVG（矢量输出；无图形界面环境不要调用 show()）
        plot.saveAsSvg("sine_wave.svg");
        System.out.println("已保存 sine_wave.svg");
        System.out.println("x 长度 = " + x.length());
        System.out.println("y 长度 = " + y.length());
        System.out.println("y[0] = " + y.get(0));
        System.out.println("y[25] ~ " + y.get(25));
    }
}
```

本机实测（`javac` 对 `target/classes` 编译，运行退出码 0）：
`已保存 sine_wave.svg`、`x 长度 = 100`、`y 长度 = 100`、`y[0] = 0.0`、
`y[25]` = 0.5780525851065732（浮点；`linspace(0, 10, 100)` 第 25 点
x ~ 2.52525，sin ~ 0.57805）。SVG 已写出（5473 字节）。

### 依赖配置

**yishape-math** 核心库包含 SVG 后端（零外部依赖）。若需要 **ECharts** 或 **JavaFX** 后端，需额外添加 `yishape-plot-ext` 依赖：

```xml
<!-- Maven -->
<dependency>
    <groupId>com.yishape.lab</groupId>
    <artifactId>yishape-plot-ext</artifactId>
    <version>0.5.0</version>
</dependency>
```

#### SPI 自动发现机制

`yishape-plot-ext` 使用 Java SPI（Service Provider Interface）自动注册绘图后端，**零配置即用**：

1. `yishape-plot-ext.jar` 中包含 `META-INF/services/com.yishape.lab.math.plot.IPlotProvider` 文件
2. 当 classpath 上存在该 JAR 时，`PlotFactory` 通过 `ServiceLoader` 自动发现并注册 `EchartsPlot` 和 `JavaFxPlot`
3. 调用 `Plots.ofEcharts()` 或 `Plots.ofJavaFx()` 时直接使用已注册的后端

```java
// 前提：classpath 上有 yishape-plot-ext.jar
// 无需手动注册，SPI 自动完成

// 直接使用 Echarts 后端
IPlot plot = Plots.ofEcharts(800, 600);

// 或设置全局默认
Plots.setProvider(PlotProvider.Echarts);
```

> **注意**：如果没有 `yishape-plot-ext` 依赖，调用 `Plots.ofEcharts()` 或 `Plots.ofJavaFx()` 会抛出 `PlotException`。

---

### 基础示例

```java
// 创建画布（宽800 × 高600）
IPlot plot = Plots.of(800, 600);

// 线图
IVector<Double> x = Linalg.linspace(0.0, 10.0, 100);
IVector<Double> y = x.map(v -> Math.sin(v));
Plots.line(x, y).show();  // 显示正弦波

// 散点图
IVector<Double> xs = Linalg.randn(100);
IVector<Double> ys = xs.map(v -> v * 2.5 + Math.random() * 0.5);
Plots.scatter(xs, ys).show();

// 柱状图
IVector<Double> sales = Linalg.vector(new double[]{120, 75, 230, 180, 90});
Plots.bar(List.of("Mon", "Tue", "Wed", "Thu", "Fri"), sales).show();

// 直方图
IVector<Double> data = Linalg.randn(1000);
Plots.hist(data, true).show();  // true = 显示拟合曲线

// 饼图
IVector<Double> shares = Linalg.vector(new double[]{35, 25, 20, 12, 8});
Plots.pie(shares, List.of("A", "B", "C", "D", "E")).show();

// 箱线图
IVector<Double> group1 = Linalg.randn(50).map(v -> v * 10 + 70);
Plots.boxplot(group1, List.of("Control")).show();

// 保存为 HTML（交互式，可缩放）
Plots.line(x, y).saveAsHtml("sine_wave.html");
```

#### 图表展示

以下展示了YiShape-Math支持的各种图表类型，点击图片可查看详细的使用示例：

##### 基础图表

| 图表类型 | 示例图片 | 描述 | 图表类型 | 示例图片 | 描述 |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **线图** | [![单向量线图示例](../images/line.png)](Visualization-Plotting.md#单向量线图) | 展示数据随时间的变化趋势| **多组线图** | [![多组线图示例](../images/line_multi.png)](Visualization-Plotting.md#多组线图) | 比较不同组别的数据趋势|
| **散点图** | [![散点图示例](../images/scatter.png)](Visualization-Plotting.md#基础散点图) | 展示两个变量之间的关系| **多组散点图** | [![多组散点图示例](../images/scatter_multi.png)](Visualization-Plotting.md#多组散点图) | 比较不同组别的数据分布|
| **饼图** | [![饼图示例](../images/pie.png)](Visualization-Plotting.md#饼图) | 展示各部分占整体的比例| **柱状图** | [![柱状图示例](../images/bar.png)](Visualization-Plotting.md#基础柱状图) | 比较不同类别的数值大小|
| **分组柱状图** | [![分组柱状图示例](../images/grouped_bar.png)](Visualization-Plotting.md#分组柱状图) | 多维度比较分析| **直方图** | [![直方图示例](../images/hist.png)](Visualization-Plotting.md#直方图) | 展示数据的分布情况|

##### 极坐标图表

| 图表类型 | 示例图片 | 描述 | 图表类型 | 示例图片 | 描述 |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **极坐标柱状图** | [![极坐标柱状图示例](../images/polar_bar.png)](Visualization-Plotting.md#极坐标柱状图) | 在极坐标系中展示柱状图| **极坐标线图** | [![极坐标线图示例](../images/polar_line.png)](Visualization-Plotting.md#极坐标线图) | 在极坐标系中展示线图|
| **极坐标散点图** | [![极坐标散点图示例](../images/polar_scatter.png)](Visualization-Plotting.md#极坐标散点图) | 在极坐标系中展示散点图| | | |

##### 统计图表

| 图表类型 | 示例图片 | 描述 | 图表类型 | 示例图片 | 描述 |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **单组箱线图** | [![单组箱线图示例](../images/boxplot.png)](Visualization-Plotting.md#单组箱线图) | 展示单一数据集的分布特征和异常值| **多组箱线图** | [![多组箱线图示例](../images/boxplot_multi.png)](Visualization-Plotting.md#多组箱线图) | 比较多个数据组的分布特征和异常值|
| **单组小提琴图** | [![单组小提琴图示例](../images/violinplot.png)](Visualization-Plotting.md#单组小提琴图) | 展示单一数据集的分布形状和统计特征| **多组小提琴图** | [![多组小提琴图示例](../images/violinplot_multi.png)](Visualization-Plotting.md#多组小提琴图) | 比较多个数据组的分布形状和统计特征|
| **K线图** | [![K线图示例](../images/candlestick.png)](Visualization-Plotting.md#k线图蜡烛图) | 展示金融数据的开盘价、收盘价等| | | |

##### 特殊图表

| 图表类型 | 示例图片 | 描述 | 图表类型 | 示例图片 | 描述 |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **漏斗图** | [![漏斗图示例](../images/funnel.png)](Visualization-Plotting.md#漏斗图) | 展示流程中各个阶段的转化情况| **桑基图** | [![桑基图示例](../images/sankey.png)](Visualization-Plotting.md#桑基图) | 展示数据在多个节点之间的流动|
| **旭日图** | [![旭日图示例](../images/sunburst.png)](Visualization-Plotting.md#旭日图) | 展示层次数据的比例关系| **主题河流图** | [![主题河流图示例](../images/theme_river.png)](Visualization-Plotting.md#主题河流图) | 展示时间序列数据中不同主题的变化|
| **树图** | [![树图示例](../images/tree.png)](Visualization-Plotting.md#树图) | 展示层次结构数据| **矩形树图** | [![矩形树图示例](../images/treemap.png)](Visualization-Plotting.md#矩形树图) | 通过矩形面积大小表示数据量|
| **关系图** | [![关系图示例](../images/graph.png)](Visualization-Plotting.md#关系图) | 展示节点之间的连接关系| **平行坐标图** | [![平行坐标图示例](../images/parallel.png)](Visualization-Plotting.md#平行坐标图) | 展示多维数据的分布和关系|

##### 增强图表

| 图表类型 | 示例图片 | 描述 | 图表类型 | 示例图片 | 描述 |
|---------------------|------------------|-------------------|---------------------|------------------|-------------------|
| **热力图** | [![热力图示例](../images/heatmap.png)](Visualization-Plotting.md#热力图) | 通过颜色深浅表示二维数据大小| **雷达图** | [![雷达图示例](../images/radar.png)](Visualization-Plotting.md#雷达图) | 展示多维数据的分布情况|
| **仪表盘** | [![仪表盘示例](../images/gauge.png)](Visualization-Plotting.md#仪表盘) | 展示单一指标的当前值| | | |

##### 扩展二维（`IPlot` 扩展）

| API | 含义 |
|-----|------|
| `area` | 面积图 |
| `step` | 阶梯图 |
| `barh` | 水平柱状图 |
| `barStacked` | 堆叠柱状图 |
| `errorbar` | 误差棒 |
| `scatter(..., sizes)` | 气泡散点 |
| `regplot` | 回归线（可选置信带） |
| `kdeplot` | 一维 KDE |
| `pairplot` | 配对图 |
| `jointplot` | 联合分布 + 边际 |
| `qqplot` | Q–Q 图 |
| `lineWithSecondaryY` | 双 Y 轴曲线 |
| `subplots` / `subplot` | 子图网格与选定子图 |

## 核心类

### 绘图后端

本库**二维**绘图支持三种后端，彼此独立选用（后两者通过全局 Provider 切换；SVG 为专用工厂，不经 Provider）：

| 后端 | 入口 / 类型 | 依赖 | 适合的场景 |
|------|----------------|------|------------|
| **SVG** | `Plots.ofSvg(...)` 或 `Plots.setProvider(PlotProvider.Svg)` 后 `Plots.of(...)` | yishape-math（内置） | **无 JavaFX 图形环境**（如部分 CI、纯批处理）、需要**真矢量** `.svg`（放大不糊、可编辑）、文档/论文插图、对依赖与启动成本敏感的服务端出图。 |
| **JavaFX** | `Plots.ofJavaFx(...)` 或 `Plots.setProvider(PlotProvider.JavaFx)` 后 `Plots.of(...)` | yishape-plot-ext | 桌面应用、`show()` 弹窗预览、与 JavaFX / Swing 画布集成；默认功能最全。此后端上的 `saveAsSvg` 通常是**画布快照封装**（与纯矢量 SVG 后端不同） |
| **ECharts** | `Plots.ofEcharts(...)` 或 `Plots.setProvider(PlotProvider.Echarts)` 后 `Plots.of(...)` | yishape-plot-ext | 浏览器内**交互**（缩放、tooltip、图例联动）、`saveAsHtml` / `toJson` 直接对接前端或内嵌报表；适合 Web 形态交付。 |

> **注意**：JavaFX 与 ECharts 后端需要 classpath 上存在 `yishape-plot-ext`。

#### 后端加载机制

- **SVG**：直接由 `PlotFactory` 创建，无需额外依赖
- **JavaFX / ECharts**：通过 **Java SPI（Service Provider Interface）** 自动发现
  - `yishape-plot-ext.jar` 包含 `META-INF/services/com.yishape.lab.math.plot.IPlotProvider`
  - `PlotFactory.loadProviders()` 使用 `ServiceLoader` 扫描并注册提供者
  - 首次调用 `Plots.ofEcharts()` 或 `Plots.ofJavaFx()` 时自动触发加载

- **二维**：`Plots.setProvider(PlotProvider.JavaFx | Echarts | Svg)`，默认 **Svg**；矢量 SVG 也可用专用工厂 `Plots.ofSvg`，不修改全局 Provider。
- **三维**：`Plots.setProvider3d(PlotProvider3d.JavaFx | EchartsGL)`，默认 **JavaFx**（桌面）；EchartsGL 为交互 WebGL。（三维暂无独立「纯 SVG 几何」后端，仍以 JavaFX / ECharts GL 为主选项。）

### Plots 绘图工厂类

`Plots` 类提供了创建各种图表类型的静态工厂方法，是绘图功能的主要入口点。该类提供了简洁的API来快速创建和配置图表。

#### 主要工厂方法

```java
// 全局后端（可随时切换）
Plots.setProvider(PlotProvider.JavaFx);    // 或 PlotProvider.Echarts
Plots.setProvider3d(Plots.PlotProvider3d.EchartsGL); // 或 PlotProvider3d.JavaFx

IPlot plot2d = Plots.of();
IPlot sized = Plots.of(800, 600);
IPlot themed = Plots.of(800, 600, "dark");

I3dPlot plot3d = Plots.of3d();
I3dPlot sized3 = Plots.of3d(800, 600);
I3dPlot themed3 = Plots.of3d(800, 600, "dark");

// 另有大量静态方法如 Plots.line(x,y)，等价于链式调用
```

#### 使用示例

```java
// 基础使用
IPlot plot = Plots.of(800, 600);
plot.setTitle("我的图表");
plot.line(x, y);
plot.show();

// 链式调用
Plots.of(800, 600)
    .title("线图演示")
    .xlabel("X轴")
    .ylabel("Y轴")
    .line(x, y)
    .show();

// 直接创建特定图表
Plots.line(x, y).saveAsHtml("line_chart.html"); // 线图
Plots.scatter(x, y).saveAsHtml("scatter_chart.html"); // 散点图
Plots.pie(data).saveAsHtml("pie_chart.html"); // 饼图
Plots.boxplot(data).saveAsHtml("boxplot_chart.html"); // 箱线图
Plots.violinplot(data).saveAsHtml("violin_chart.html"); // 小提琴图
```

### IPlot 接口

`IPlot` 是**二维**绘图的契约；常见实现为 **`SvgPlot`**（`Plots.of` / `Plots.ofSvg`，默认）、**`JavaFxPlot`**（`Plots.ofJavaFx`），以及 **`EChartsPlot`**（`Plots.ofEcharts`）。数据多为 `com.yishape.lab.math.linalg.IVector` / `IMatrix`。同一几何语义通常存在无样式、`PlotStyle` 与样式字符串多套重载。

下表汇总**代表性方法分组**——完整列表见 [**IPlot.java**](../../src/main/java/com/yishape/lab/math/plot/IPlot.java)。

| 分类 | 方法（节选） |
|------|----------------|
| 基础 | `line`、`scatter`、`pie`、`bar`、`hist` 及 hue / 样式重载 |
| 极坐标 | `polarBar`、`polarLine`、`polarScatter` |
| 统计 | `boxplot`、`violinplot`、`candlestick` |
| 关系数据 | `funnel`、`sankey`、`sunburst`、`themeRiver`、`tree`、`treemap`、`graph`、`parallel` |
| 矩阵| `heatmap`、`radar`、`gauge` |
| 扩展二维 | `area`、`step`、`barh`、`barStacked`、`errorbar`、`scatter(x,y,sizes)`、`regplot`、`kdeplot`、`pairplot`、`jointplot`、`qqplot`、`lineWithSecondaryY`、`subplots`、`subplot` |
| 坐标轴 | `xscale`、`yscale`、`y2label` |
| 样式主题 | `setDefaultStyle`、`setPalette`、`enableStyleSystem`、`enableThemeSystem`、`applyTheme`、`createGradientTheme`、`createMonochromeTheme` |
| 流式视图 | `title`、`xlabel`、`ylabel`、`size`、`theme`、`show` |
| 导出 | `saveAsHtml`、`saveAsSvg`、`saveAsPng`、`toBase64Svg`、`toBase64Png`、`toHtml`、`toJson` |
| 命令式视图 | `setTitle`、`setXlabel`、`setYlabel`、`setXticks`、`setYticks`、`getWidth`、`getHeight`、`getTheme` |

最小链式示例：

```java
import com.yishape.lab.math.plot.AxisTicks;
Plots.of(800, 600)
    .line(x, y, "C0-")
    .title("演示")
    .saveAsHtml("demo.html");
```

### AxisTicks 类

`AxisTicks` 类用于配置坐标轴的刻度和标签，提供灵活的坐标轴定制功能。

```java
public class AxisTicks {
    // 构造函数
    public AxisTicks();
    public AxisTicks(IVector tickValues);
    public AxisTicks(IVector tickValues, List<String> tickLabels);
    
    // 属性访问
    public IVector getTickValues();
    public void setTickValues(IVector tickValues);
    public List<String> getTickLabels();
    public void setTickLabels(List<String> tickLabels);
    
    // 工具方法
    public void addTickLabel(String label);
    public boolean hasTickValues();
    public boolean hasTickLabels();
}
```

### PlotException 类

`PlotException` 是绘图过程中使用的专用异常类，用于处理各种绘图错误和异常情况。

```java
public class PlotException extends RuntimeException {
    // 构造函数
    public PlotException(String message);
    public PlotException(String message, Throwable cause);
    public PlotException(Throwable cause);
}
```

#### 异常类型

- **数据验证异常**: 当输入数据不符合要求时抛出
- **渲染异常**: 当图表渲染过程中出现错误时抛出
- **配置异常**: 当图表配置参数无效时抛出
- **文件操作异常**: 当保存或读取文件时出现错误时抛出

#### 使用示例

```java
try {
    IPlot plot = Plots.of(800, 600);
    plot.line(x, y);
    plot.saveAsHtml("chart.html");
} catch (PlotException e) {
    System.err.println("绘图错误: " + e.getMessage());
    // 处理绘图异常
} catch (Exception e) {
    System.err.println("未知错误: " + e.getMessage());
    // 处理其他异常
}
```

---

## 主要实现类

| 维度 | 类 | 说明 |
|------|-----|------|
| 二维 | `JavaFxPlot` | JavaFX 画布；桌面 `show()` |
| 二维 | `EchartsPlot` | ECharts HTML / JSON |
| 二维 | `SvgPlot` | 纯矢量 SVG 元素绘制；`Plots.ofSvg`；适合无 JavaFX 与真 SVG 导出 |
| 三维 | `JavaFx3dPlot` | JavaFX 3D；`saveAsHtml` 为含 **PNG** 快照的页面 |
| 三维 | `Echarts3dPlot` | 可漫游 WebGL 场景（CDN 载入 ECharts/ECharts GL） |

旧文档出现的 **`RerePlot` 已不存在**——类型请写 **`IPlot`** / **`I3dPlot`**。

## 3D数据可视化

3D数据可视化包提供了丰富的三维图表绘制功能，支持两种实现后端，满足不同应用场景的需求。

### 3D后端选择

```java
// 默认三维后端是 JavaFx；Web/交互式可用 EchartsGL
I3dPlot plot = Plots.of3d(800, 600);

// 切换到 ECharts GL 后端（Web / 交互式）
Plots.setProvider3d(Plots.PlotProvider3d.EchartsGL);
I3dPlot plot2 = Plots.of3d(800, 600);

// 切换到 JavaFX 3D 后端（桌面应用）
Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
```

### 3D核心接口

#### I3dPlot 接口

`I3dPlot` 契约与 **完整重载**（含 `PlotStyle` / 样式字符串、`route3d`、`grouped bar3d`、`radar3d` 系列名等）见源码 [**I3dPlot.java**](../../src/main/java/com/yishape/lab/math/plot/I3dPlot.java)。

| 分类 | API（节选） |
|------|-------------|
| 关系与分布 | `scatter3d`、`scatterBubble3d`、`line3d`、`route3d`、`density3d` |
| 统计 | `bar3d`（含 `BarExtrusion3D`、`hue` 分组）、`pie3d`、`hist3d`、`boxplot3d` |
| 曲面与网格 | `surface3d`、`contour3d`、`wireframe3d`、`heatmap3d`、`waterfall3d`、`terrain3d`、`areaFill3d` |
| 矢量 | `vectorField3d`、`streamlines3d` |
| 关系 / 多维 | `graph3d`、`radar3d` |
| 样式与主题 | 与二维类似的 `setDefaultStyle`、`applyTheme`、`setPalette`、`enableThemeSystem` … |
| 视图与导出 | `title`、`xlabel`、`ylabel`、`zlabel`、`size`、`theme`、`show`、`saveAsHtml`、`toHtml`、`toJson` |

> **后端差异**：`Echarts3dPlot` 的 `saveAsHtml` / `toHtml` 产出可交互 GL 页面（需网络加载 CDN）；`JavaFx3dPlot` 的 `saveAsHtml` 实为 **快照 PNG** 嵌入 HTML，`show()` 为桌面 Stage；大数据散点可考虑先降采样或使用 `Plots.setProvider3d(EchartsGL)`。

### 3D柱状图柱体形状

```java
public enum BarExtrusion3D {
    BOX,        // 长方体柱（默认）
    CYLINDER,   // 圆柱体
    CONE        // 圆锥体
}
```

### 3D图表使用示例

#### 基础3D散点图

```java
// 生成3D数据
IVector<Double> x = Linalg.randn(100);
IVector<Double> y = Linalg.randn(100);
IVector<Double> z = Linalg.randn(100);

// 创建3D散点图（ECharts GL后端，可交互）
Plots.of3d(800, 600)
    .scatter3d(x, y, z)
    .title("3D Gaussian Cloud")
    .xlabel("X")
    .ylabel("Y")
    .zlabel("Z")
    .saveAsHtml("scatter3d.html");  // 生成可交互的Web图表
```

#### 带分组的3D散点图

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

#### 3D曲面图

```java
// 创建网格数据
int nx = 30, ny = 25;
IVector<Double> x = Linalg.vector(IntStream.range(0, nx).mapToDouble(i -> i * 0.2).toArray());
IVector<Double> y = Linalg.vector(IntStream.range(0, ny).mapToDouble(j -> j * 0.2).toArray());

// 计算Z值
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

#### 3D柱状图

```java
List<String> categories = List.of("Product A", "Product B", "Product C", "Product D");
IVector<Double> values = Linalg.vector(new double[]{120, 200, 150, 80});

// BOX柱体（默认）
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.BOX)
    .title("3D Bar Chart - Box Style")
    .saveAsHtml("bar3d_box.html");

// CYLINDER柱体
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.CYLINDER)
    .title("3D Bar Chart - Cylinder Style")
    .saveAsHtml("bar3d_cylinder.html");

// CONE柱体
Plots.of3d(800, 600)
    .bar3d(categories, values, I3dPlot.BarExtrusion3D.CONE)
    .title("3D Bar Chart - Cone Style")
    .saveAsHtml("bar3d_cone.html");
```

#### 3D向量场

```java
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

### 3D性能优化

> **警告**：HEAD 上的 `scatter3d` **每个样本画一个点**，三维路径**没有**
> 「超过 2000 点自动降到约 5000 点」的降采样（本页早期版本曾写过这两条，
> `I3dPlot.scatter3d` 与 `yishape-math` 源码中均不存在该逻辑）。
> 确实存在的 5000 默认值是 **二维 SVG** 散点的像素桶降采样上限
> `ChartConfig.maxScatterPoints`（`SvgPlot.maxScatterPoints(int)` 可改）。
> 大规模三维散点请先在数据侧降采样，如下例。

```java
// 绘图前在数据侧降采样（三维无自动抽取）
IVector<Double> x = Linalg.randn(10000);
IVector<Double> y = Linalg.randn(10000);
IVector<Double> z = Linalg.randn(10000);
IVector<Double> x1k = x.slice(0, 10000, 10);   // 每 10 个点取 1 个
IVector<Double> y1k = y.slice(0, 10000, 10);
IVector<Double> z1k = z.slice(0, 10000, 10);

Plots.of3d(800, 600)
    .scatter3d(x1k, y1k, z1k)
    .title("Large Dataset (manually decimated)")
    .saveAsHtml("large_scatter3d.html");
```

### 3D主题系统

```java
// 使用预设主题
Plots.of3d(800, 600, "dark")     // 深色主题
    .scatter3d(x, y, z)
    .saveAsHtml("dark_theme.html");

Plots.of3d(800, 600, "futuristic")  // 未来风格主题
    .scatter3d(x, y, z)
    .saveAsHtml("futuristic_theme.html");

// JavaFX 3D 后端支持自定义材质和光照配置（需要 yishape-plot-ext）
Plots.setProvider3d(Plots.PlotProvider3d.JavaFx);
JavaFx3dPlot plot = (JavaFx3dPlot) Plots.of3d(800, 600);
plot.scatter3d(x, y, z).show();
```

### 3D图表特性对比

| 特性| JavaFX 3D | ECharts GL |
|--------------|-----------|------------|
| **交互方式**| 桌面鼠标拖拽| Web鼠标+触摸|
| **导出格式**| PNG快照| 交互式HTML|
| **性能**| 大数据量需降采样| WebGL硬件加速|
| **部署方式**| 桌面应用| Web浏览器|
| **旋转缩放**| 支持| 支持|
| **图例显示**| 2D叠加层| 原生支持|
| **工具提示**| 支持| 原生支持|

## 基础图表

### 线图

线图用于展示数据随时间或其他连续变量的变化趋势，是数据可视化中最常用的图表类型之一。

#### 单向量线图

使用索引作为X轴，适用于展示单一数据序列的变化趋势。

![单向量线图示例](../images/line.png)

```java
// 创建线图（使用索引作为X轴）
IPlot plot = Plots.of(800, 600);
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.line(y);
plot.setTitle("单向量线图");
plot.saveAsHtml("single_line_chart.html");
```

#### 双向量线图

指定X和Y轴数据，适用于展示两个变量之间的关系。

```java
// 创建线图（指定X和Y轴数据）
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.line(x, y);
plot.setTitle("双向量线图");
plot.setXlabel("时间");
plot.setYlabel("数值");
plot.saveAsHtml("chart.html");
```

#### 多组线图

使用hue参数分组显示多条线，适用于比较不同组别的数据趋势。

![多组线图示例](../images/line_multi.png)

```java
// 创建多组线图
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
List<String> hue = Arrays.asList("组A", "组A", "组A", "组A", "组A", 
                                "组B", "组B", "组B", "组B", "组B");
plot.line(x, y, hue);
plot.setTitle("多组线图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建线图
IPlot plot = Plots.of(800, 600, "dark")
    .title("销售趋势图", "2024年各月销售数据")
    .xlabel("月份")
    .ylabel("销售额（万元）")
    .line(x, y)
    .show();
```

### 散点图

散点图用于展示两个连续变量之间的关系，能够直观地显示数据的分布模式和相关性。

#### 基础散点图

展示两个变量之间的基本关系，适用于相关性分析。

![散点图示例](../images/scatter.png)

```java
// 创建散点图
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.scatter(x, y);
plot.setTitle("散点图");
plot.saveAsHtml("chart.html"); // 散点图
```

#### 多组散点图

使用不同颜色或形状区分不同组别的数据点，适用于比较分析。

![多组散点图示例](../images/scatter_multi.png)

```java
// 创建多组散点图
IPlot plot = Plots.of(800, 600);
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
IVector<Double> y = Linalg.vector(new double[]{10, 20, 15, 30, 25, 15, 25, 20, 35, 30});
List<String> hue = Arrays.asList("类别A", "类别A", "类别A", "类别A", "类别A",
                                "类别B", "类别B", "类别B", "类别B", "类别B");
plot.scatter(x, y, hue);
plot.setTitle("多组散点图");
plot.saveAsHtml("chart.html"); // 多组散点图
```

#### 流式API示例

```java
// 使用流式API创建散点图
IPlot plot = Plots.of(800, 600)
    .title("身高体重关系图", "不同年龄段的身高体重分布")
    .xlabel("身高（cm）")
    .ylabel("体重（kg）")
    .scatter(height, weight)
    .show();
```

### 饼图

饼图用于展示各部分占整体的比例，适用于分类数据的可视化。

![饼图示例](../images/pie.png)

```java
// 创建饼图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{30, 25, 20, 15, 10});
plot.pie(data);
plot.setTitle("饼图");
plot.saveAsHtml("chart.html"); // 饼图
```

#### 流式API示例

```java
// 使用流式API创建饼图
IPlot plot = Plots.of(600, 600)
    .title("市场份额分布", "2024年各产品线市场份额")
    .pie(marketShare)
    .show();
```

### 柱状图

柱状图用于比较不同类别的数值大小，是数据可视化中最常用的图表类型之一。

#### 基础柱状图

展示单一维度的数据比较，适用于类别数据的可视化。

![柱状图示例](../images/bar.png)

```java
// 创建柱状图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
plot.bar(data);
plot.setTitle("柱状图");
plot.saveAsHtml("chart.html"); // 柱状图
```

#### 分组柱状图

使用hue参数分组显示多个系列的数据，适用于多维度比较分析。

![分组柱状图示例](../images/grouped_bar.png)

```java
// 创建分组柱状图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> hue = Arrays.asList("组A", "组B", "组A", "组B", "组A");
plot.bar(data, hue);
plot.setTitle("分组柱状图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建柱状图
IPlot plot = Plots.of(800, 600)
    .title("销售业绩对比", "2024年各季度销售数据")
    .xlabel("季度")
    .ylabel("销售额（万元）")
    .bar(salesData)
    .show();
```

### 直方图

直方图用于展示数据的分布情况，能够直观地显示数据的集中趋势和离散程度。

![直方图示例](../images/hist.png)

```java
// 创建直方图（带拟合线）
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1.2, 2.3, 1.8, 3.1, 2.7, 1.5, 2.9, 3.2, 2.1, 2.8});
plot.hist(data, true); // true表示显示正态分布拟合线
plot.setTitle("直方图");
plot.setXlabel("数值区间");
plot.setYlabel("频次");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建直方图
IPlot plot = Plots.of(800, 600)
    .title("数据分布直方图", "样本数据的正态分布拟合")
    .xlabel("数值区间")
    .ylabel("频次")
    .hist(data, true)
    .show();
```

## 极坐标图表

极坐标图表使用极坐标系展示数据，适用于周期性数据或需要从中心向外展示数据的场景。极坐标图表通过角度和半径来表示数据，特别适合展示具有周期性特征的数据。

### 极坐标图表特点

- **角度轴**: 表示数据的分类或时间维度
- **半径轴**: 表示数据的大小或数值
- **周期性展示**: 适合展示具有周期性特征的数据
- **视觉冲击力**: 提供独特的视觉效果，增强数据表现力

### 极坐标柱状图

在极坐标系中展示柱状图，适用于周期性数据的可视化。

![极坐标柱状图示例](../images/polar_bar.png)

```java
// 创建极坐标柱状图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
plot.polarBar(data, categories);
plot.setTitle("极坐标柱状图");
plot.saveAsHtml("chart.html"); // 极坐标柱状图
```

#### 流式API示例

```java
// 使用流式API创建极坐标柱状图
IPlot plot = Plots.of(600, 600)
    .title("风向玫瑰图", "24小时风向分布")
    .polarBar(windData, directions)
    .show();
```

### 极坐标线图

在极坐标系中展示线图，适用于周期性趋势数据的可视化。

![极坐标线图示例](../images/polar_line.png)

```java
// 创建极坐标线图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
plot.polarLine(data, categories);
plot.setTitle("极坐标线图");
plot.saveAsHtml("chart.html");
```

### 极坐标散点图

在极坐标系中展示散点图，适用于极坐标数据的分布可视化。

![极坐标散点图示例](../images/polar_scatter.png)

```java
// 创建极坐标散点图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{10, 20, 15, 30, 25});
List<String> categories = Arrays.asList("类别A", "类别B", "类别C", "类别D", "类别E");
plot.polarScatter(data, categories);
plot.setTitle("极坐标散点图");
plot.saveAsHtml("chart.html"); // 极坐标散点图
```

## 统计图表

统计图表用于展示数据的统计特征，包括分布、异常值、趋势等统计信息。这些图表帮助分析数据的统计性质，识别数据模式和异常情况。

### 统计图表特点

- **数据分布**: 展示数据的分布特征和集中趋势
- **异常值检测**: 识别数据中的异常值和离群点
- **统计指标**: 显示均值、中位数、四分位数等统计指标
- **比较分析**: 支持多组数据的统计比较

### 箱线图

箱线图用于展示数据的分布特征，包括中位数、四分位数、异常值等统计信息。

#### 单组箱线图

展示单一数据集的分布情况，包含中位数、四分位数、异常值等关键统计信息。

![单组箱线图示例](../images/boxplot.png)

```java
// 创建单组箱线图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
plot.boxplot(data);
plot.setTitle("单组箱线图", "数据分布统计特征分析");
plot.setXlabel("数据集");
plot.setYlabel("数值");
plot.saveAsHtml("single_boxplot.html"); // 单组箱线图
```

#### 多组箱线图

比较多个数据组的分布情况，适用于对比分析不同组别的统计特征。

![多组箱线图示例](../images/boxplot_multi.png)

```java
// 创建多组箱线图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                     2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
List<String> labels = Arrays.asList("组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A",
                                   "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B");
plot.boxplot(data, labels);
plot.setTitle("多组箱线图对比", "不同组别的数据分布对比分析");
plot.setXlabel("组别");
plot.setYlabel("数值");
plot.saveAsHtml("multi_boxplot.html"); // 多组箱线图
```

#### 流式API示例

```java
// 使用流式API创建单组箱线图
IPlot plot = Plots.of(800, 600)
    .title("数据分布箱线图", "各指标的数据分布情况")
    .xlabel("指标")
    .ylabel("数值")
    .boxplot(data)
    .show();

// 使用流式API创建多组箱线图
IPlot multiPlot = Plots.of(800, 600)
    .title("多组数据分布对比", "不同组别的统计特征对比")
    .xlabel("组别")
    .ylabel("数值")
    .boxplot(data, labels)
    .show();
```

### 小提琴图

小提琴图结合了箱线图和密度图的特点，能够同时展示数据的分布形状和统计特征，适用于数据分布的可视化分析。

#### 单组小提琴图

展示单一数据集的分布情况，包含密度曲线和箱线图信息。

![单组小提琴图示例](../images/violinplot.png)

```java
// 创建小提琴图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
plot.violinplot(data);
plot.setTitle("数据分布小提琴图", "展示数据的分布形状和统计特征");
plot.setXlabel("数值");
plot.setYlabel("密度");
plot.saveAsHtml("violin_plot.html");
```

#### 多组小提琴图

比较多个数据组的分布情况，适用于对比分析。

![多组小提琴图示例](../images/violinplot_multi.png)

```java
// 创建多组小提琴图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 
                                     2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
List<String> labels = Arrays.asList("组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A", "组A",
                                   "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B", "组B");
plot.violinplot(data, labels);
plot.setTitle("多组数据分布对比", "不同组别的数据分布对比分析");
plot.setXlabel("组别");
plot.setYlabel("密度");
plot.saveAsHtml("multi_violin_plot.html");
```

#### 流式API示例

```java
// 使用流式API创建小提琴图
IPlot plot = Plots.of(800, 600)
    .title("数据分布分析", "小提琴图展示数据分布特征")
    .xlabel("数值")
    .ylabel("密度")
    .violinplot(data)
    .show();
```

### K线图（蜡烛图）

K线图用于展示金融数据的开盘价、收盘价、最高价、最低价，是金融分析中常用的图表类型。

![K线图示例](../images/candlestick.png)

```java
// 创建K线图
IPlot plot = Plots.of(800, 600);
// 数据格式：[开盘价, 收盘价, 最低价, 最高价]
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
plot.setTitle("K线图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建K线图
IPlot plot = Plots.of(1000, 600)
    .title("股票价格K线图", "2024年1月股价走势")
    .xlabel("日期")
    .ylabel("价格（元）")
    .candlestick(priceData, dates)
    .show();
```

## 特殊图表

特殊图表用于展示复杂的数据关系和层次结构，包括流程、网络、层次等特殊数据可视化需求。这些图表能够处理复杂的数据结构，提供直观的可视化效果。

### 特殊图表特点

- **复杂关系**: 展示数据之间的复杂关联关系
- **层次结构**: 支持多层次的树形和嵌套结构
- **流程展示**: 清晰展示数据流转和转换过程
- **交互性强**: 提供丰富的交互功能和动态效果

### 漏斗图

漏斗图用于展示流程中各个阶段的转化情况，适用于分析用户行为路径。

![漏斗图示例](../images/funnel.png)

```java
// 创建漏斗图
IPlot plot = Plots.of(800, 600);
IVector<Double> data = Linalg.vector(new double[]{100, 80, 60, 40, 20});
List<String> labels = Arrays.asList("访问", "注册", "购买", "支付", "完成");
plot.funnel(data, labels);
plot.setTitle("漏斗图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建漏斗图
IPlot plot = Plots.of(800, 600)
    .title("用户转化漏斗", "从访问到购买的转化流程")
    .funnel(conversionData, stages)
    .show();
```

### 桑基图

桑基图用于展示数据在多个节点之间的流动情况，适用于分析数据流向和转换关系。

![桑基图示例](../images/sankey.png)

```java
// 创建桑基图
IPlot plot = Plots.of(800, 600);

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

plot.sankey(nodes, links);
plot.setTitle("桑基图");
plot.saveAsHtml("chart.html");

// 辅助方法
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

#### 流式API示例

```java
// 使用流式API创建桑基图
IPlot plot = Plots.of(1000, 600)
    .title("数据流向图", "各系统间的数据流转情况")
    .sankey(nodes, links)
    .show();
```

### 旭日图

旭日图用于展示层次数据的比例关系，适用于展示树形结构数据的分布情况。

![旭日图示例](../images/sunburst.png)

```java
// 创建旭日图
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> sunburstData = new ArrayList<>();
sunburstData.add(createSunburstNode("root", "根节点", 100));
sunburstData.add(createSunburstNode("child1", "子节点1", 60, "root"));
sunburstData.add(createSunburstNode("child2", "子节点2", 40, "root"));
sunburstData.add(createSunburstNode("grandchild1", "孙节点1", 30, "child1"));
sunburstData.add(createSunburstNode("grandchild2", "孙节点2", 30, "child1"));

plot.sunburst(sunburstData);
plot.setTitle("旭日图");
plot.saveAsHtml("chart.html");

// 辅助方法
private static Map<String, Object> createSunburstNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### 流式API示例

```java
// 使用流式API创建旭日图
IPlot plot = Plots.of(800, 800)
    .title("组织架构图", "公司各部门人员分布")
    .sunburst(orgData)
    .show();
```

### 主题河流图

主题河流图用于展示时间序列数据中不同主题的变化趋势，适用于分析多维度时间数据。

![主题河流图示例](../images/theme_river.png)

```java
// 创建主题河流图
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> themeRiverData = new ArrayList<>();
themeRiverData.add(createThemeRiverNode("2024-01-01", "类别A", 10));
themeRiverData.add(createThemeRiverNode("2024-01-01", "类别B", 20));
themeRiverData.add(createThemeRiverNode("2024-01-02", "类别A", 15));
themeRiverData.add(createThemeRiverNode("2024-01-02", "类别B", 25));

List<String> categories = Arrays.asList("类别A", "类别B");
plot.themeRiver(themeRiverData, categories);
plot.setTitle("主题河流图");
plot.saveAsHtml("chart.html");

// 辅助方法
private static Map<String, Object> createThemeRiverNode(String time, String category, int value) {
    Map<String, Object> node = new HashMap<>();
    node.put("time", time);
    node.put("category", category);
    node.put("value", value);
    return node;
}
```

#### 流式API示例

```java
// 使用流式API创建主题河流图
IPlot plot = Plots.of(1200, 600)
    .title("新闻热度趋势", "各主题新闻的热度变化")
    .themeRiver(newsData, topics)
    .show();
```

### 树图

树图用于展示层次结构数据，适用于展示组织结构、分类体系等树形数据。

![树图示例](../images/tree.png)

```java
// 创建树图
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> treeData = new ArrayList<>();
treeData.add(createTreeNode("root", "根节点", 100));
treeData.add(createTreeNode("child1", "子节点1", 60, "root"));
treeData.add(createTreeNode("child2", "子节点2", 40, "root"));
treeData.add(createTreeNode("grandchild1", "孙节点1", 30, "child1"));

plot.tree(treeData);
plot.setTitle("树图");
plot.saveAsHtml("chart.html"); // 树图

// 辅助方法
private static Map<String, Object> createTreeNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### 流式API示例

```java
// 使用流式API创建树图
IPlot plot = Plots.of(1000, 800)
    .title("决策树", "机器学习决策树模型")
    .tree(decisionTreeData)
    .show();
```

### 矩形树图

矩形树图用于展示层次数据的比例关系，通过矩形面积大小表示数据量，适用于展示分类数据的分布。

![矩形树图示例](../images/treemap.png)

```java
// 创建矩形树图
IPlot plot = Plots.of(800, 600);

List<Map<String, Object>> treemapData = new ArrayList<>();
treemapData.add(createTreemapNode("root", "根节点", 100));
treemapData.add(createTreemapNode("child1", "子节点1", 60, "root"));
treemapData.add(createTreemapNode("child2", "子节点2", 40, "root"));

plot.treemap(treemapData);
plot.setTitle("矩形树图");
plot.saveAsHtml("chart.html"); // 矩形树图

// 辅助方法
private static Map<String, Object> createTreemapNode(String id, String name, int value, String parent) {
    Map<String, Object> node = new HashMap<>();
    node.put("id", id);
    node.put("name", name);
    node.put("value", value);
    node.put("parent", parent);
    return node;
}
```

#### 流式API示例

```java
// 使用流式API创建矩形树图
IPlot plot = Plots.of(800, 600)
    .title("市场份额分布", "各产品线市场份额对比")
    .treemap(marketShareData)
    .show();
```

### 关系图

关系图用于展示节点之间的连接关系，适用于网络分析、社交网络等场景。

![关系图示例](../images/graph.png)

```java
// 创建关系图
IPlot plot = Plots.of(800, 600);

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

plot.graph(nodes, links);
plot.setTitle("关系图");
plot.saveAsHtml("chart.html");

// 辅助方法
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

#### 流式API示例

```java
// 使用流式API创建关系图
IPlot plot = Plots.of(1000, 800)
    .title("社交网络图", "用户关系网络分析")
    .graph(users, relationships)
    .show();
```

### 平行坐标图

平行坐标图用于展示多维数据的分布和关系，适用于高维数据的可视化分析。

![平行坐标图示例](../images/parallel.png)

```java
// 创建平行坐标图
IPlot plot = Plots.of(800, 600);

// 创建数据矩阵
double[][] dataArray = {
    {1, 2, 3, 4},
    {2, 3, 4, 5},
    {3, 4, 5, 6},
    {4, 5, 6, 7}
};
IMatrix<Double> data = Linalg.matrix(dataArray);
List<String> dimensions = Arrays.asList("维度1", "维度2", "维度3", "维度4");

plot.parallel(data, dimensions);
plot.setTitle("平行坐标图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建平行坐标图
IPlot plot = Plots.of(1200, 600)
    .title("多维数据分布", "各维度数据的分布情况")
    .parallel(multiDimData, dimensionNames)
    .show();
```

## 增强图表

增强图表提供了更高级的可视化功能，包括热力图、雷达图、仪表盘等专业图表类型。这些图表适用于专业的数据分析和商业智能场景。

### 增强图表特点

- **专业分析**: 提供专业级的数据分析功能
- **多维展示**: 支持多维数据的可视化展示
- **实时监控**: 支持实时数据监控和KPI展示
- **交互丰富**: 提供丰富的交互功能和自定义选项

### 热力图

热力图用于展示二维数据的分布情况，通过颜色深浅表示数据大小，适用于相关性分析。

![热力图示例](../images/heatmap.png)

```java
// 创建热力图
IPlot plot = Plots.of(800, 600);

// 创建二维数据矩阵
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
plot.setTitle("热力图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建热力图
IPlot plot = Plots.of(800, 600)
    .title("相关性热力图", "各指标间的相关性分析")
    .heatmap(correlationMatrix, xLabels, yLabels)
    .show();
```

### 雷达图

雷达图用于展示多维数据的分布情况，适用于多指标对比分析。

![雷达图示例](../images/radar.png)

```java
// 创建雷达图
IPlot plot = Plots.of(800, 600);

IVector<Double> data = Linalg.vector(new double[]{80, 90, 70, 85, 95, 75});
List<String> indicators = Arrays.asList("指标1", "指标2", "指标3", "指标4", "指标5", "指标6");

plot.radar(data, indicators);
plot.setTitle("雷达图");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建雷达图
IPlot plot = Plots.of(600, 600)
    .title("能力雷达图", "各项技能能力评估")
    .radar(skillScores, skillNames)
    .show();
```

### 仪表盘

仪表盘用于展示单一指标的当前值，适用于监控面板和KPI展示。

![仪表盘示例](../images/gauge.png)

```java
// 创建仪表盘
IPlot plot = Plots.of(800, 600);

double value = 75.5f;
double max = 100.0f;
double min = 0.0f;

plot.gauge(value, max, min);
plot.setTitle("仪表盘");
plot.saveAsHtml("chart.html");
```

#### 流式API示例

```java
// 使用流式API创建仪表盘
IPlot plot = Plots.of(400, 400)
    .title("系统性能监控", "CPU使用率实时监控")
    .gauge(cpuUsage, 100.0f, 0.0f)
    .show();
```

## 图表配置

### 基本配置

```java
IPlot plot = Plots.of(800, 600, "dark"); // 设置尺寸和主题

// 设置标题
plot.setTitle("图表标题");
plot.setTitle("主标题", "副标题");

// 设置坐标轴标签
plot.setXlabel("X轴标签");
plot.setYlabel("Y轴标签");

// 设置坐标轴刻度（仅 JavaFX / ECharts 后端，见下方警告）
AxisTicks xTicks = new AxisTicks();
xTicks.setTickValues(Linalg.vector(new double[]{0, 1, 2, 3, 4, 5}));
xTicks.setTickLabels(Arrays.asList("0", "1", "2", "3", "4", "5"));
plot.setXticks(xTicks);

AxisTicks yTicks = new AxisTicks();
yTicks.setTickValues(Linalg.vector(new double[]{0, 10, 20, 30, 40, 50}));
plot.setYticks(yTicks);
```

> **警告**：内置 SVG 后端（`Plots.of(800, 600)` 的默认 Provider）上，
> `setXticks` / `setYticks` 会抛出 `UnsupportedOperationException`。
> 每个方法各实测 8 次独立调用：8/8 抛出
> `setXticks is not supported by the SVG backend`（0 次成功，确定性行为）。
> SVG 上的可用替代：把刻度文字写进 `xlabel` / `ylabel`，或改用
> `yishape-plot-ext` 提供的 JavaFX / ECharts 后端（支持 `AxisTicks`）。
> 标题与坐标轴标签（`setTitle` / `setXlabel` / `setYlabel`）在 SVG 上可用。

### 坐标轴刻度配置

`AxisTicks` 类提供了灵活的坐标轴刻度配置功能：

```java
// 创建刻度配置
AxisTicks ticks = new AxisTicks();

// 设置刻度值
ticks.setTickValues(Linalg.vector(new double[]{0, 25, 50, 75, 100}));

// 设置刻度标签
ticks.setTickLabels(Arrays.asList("0%", "25%", "50%", "75%", "100%"));

// 添加单个标签
ticks.addTickLabel("自定义标签");

// 检查配置
if (ticks.hasTickValues()) {
    System.out.println("已设置刻度值");
}
if (ticks.hasTickLabels()) {
    System.out.println("已设置刻度标签");
}

// 应用到图表
plot.setXticks(ticks);
plot.setYticks(ticks);
```

### 异常处理配置

```java
try {
    IPlot plot = Plots.of(800, 600);
    
    // 数据验证
    if (x == null || y == null) {
        throw new PlotException("数据不能为null");
    }
    if (x.length() != y.length()) {
        throw new PlotException("X和Y向量长度必须相等");
    }
    
    // 创建图表
    plot.line(x, y)
        .title("数据图表")
        .saveAsHtml("chart.html");
        
} catch (PlotException e) {
    System.err.println("绘图异常: " + e.getMessage());
    // 处理绘图相关异常
} catch (Exception e) {
    System.err.println("未知异常: " + e.getMessage());
    // 处理其他异常
}
```

### 高级配置

`IPlot`** 不包含** `getTitle()` / `Legend` / ECharts Java 模型的直接访问——请优先使用 **`title(...)`、`applyTheme`、`toJson`** 等与实现解耦的 API。若在 **EchartsPlot** 中需要深入到 `Option`，应在该实现类的扩展封装内完成（本页不展开）。

## 输出和保存

### 显示图表

```java
IPlot plot = Plots.of(800, 600);
// ... 配置图表数据 ...
plot.show(); // 在浏览器中打开图表
```

### 保存为 HTML

```java
IPlot plot = Plots.of(800, 600);
// ... 配置图表数据 ...
plot.saveAsHtml("chart.html"); // 保存为HTML文件
```

### 获取 HTML 内容

```java
IPlot plot = Plots.of(800, 600);
// ... 配置图表数据 ...
String html = plot.toHtml(); // 获取HTML字符串
System.out.println(html);
```

### 获取 JSON 配置

```java
IPlot plot = Plots.of(800, 600);
// ... 配置图表数据 ...
String json = plot.toJson(); // 获取JSON配置
System.out.println(json);
```

---

## 样式系统

YiShape-Math 实现了完整的统一样式系统，为所有图表类型提供类似 matplotlib 的样式控制功能，并支持 seaborn 风格的数据分组。该系统通过统一的内部实现彻底消除了代码重复，提供了强大而灵活的绘图能力。

### 核心特性

- **matplotlib 风格的样式表达式**（如 "r-", "b--o", "g:^"）
- **完整的样式对象系统**（PlotStyle）
- **丰富的调色板管理**（matplotlib, seaborn, echarts 等）
- **seaborn 风格的分组显示**（hue, style, size 映射）
- **多维数据分组**（同时按颜色、线型、标记分组）
- **智能主题管理**（自动推荐、样式融合）

### 快速开始

#### 基础样式表达式

```java
// 传统方式（仍然可用）
plot.line(x, y);

// 新样式方式 - 红色实线
plot.line(x, y, "r-");

// 单向量绘图（使用索引作 X 轴）
plot.line(y, "b--");        // 蓝色虚线

// 蓝色虚线带圆圈标记
plot.line(x, y, "b--o");

// 绿色点线带三角标记
plot.line(x, y, "g:^");

// 黑色圆圈散点
plot.scatter(x, y, "ko");

// 十六进制颜色
plot.line(x, y, "#FF5733-s");
```

#### PlotStyle 对象

```java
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
plot.line(x, y, style);
plot.scatter(x, y, style);

// 工厂方法
PlotStyle lineStyle = PlotStyle.line("#E74C3C", "solid", 2.5);
PlotStyle scatterStyle = PlotStyle.scatter("#3498DB", "o", 6.0);
```

#### 调色板支持

> **警告**：`setPalette`、`setDefaultStyle`、`enableStyleSystem` 在内置 SVG
> 后端上会抛出 `UnsupportedOperationException`。每个方法各实测 8 次
> （24 次调用，0 次成功）：`setPalette is not supported by the SVG backend`
> （另两个消息类似）。SVG 上实测可用的替代：
> `ColorPalette.getColor("matplotlib", 0)` + `new PlotStyle().color(c0)`
> ——已验证，写出 4719 字节 SVG。`ColorPalette` 本身与后端无关，
> 只有 `IPlot.setPalette` 开关在 SVG 上不受支持。

```java
// 设置调色板（仅 JavaFX / ECharts 后端，见上方警告）
plot.setPalette("matplotlib");

// 使用 C0-C9 颜色
plot.line(x, y, "C0-");  // matplotlib 第0个颜色
plot.line(x, y, "C1--"); // matplotlib 第1个颜色

// 切换到其他调色板
plot.setPalette("seaborn");
plot.setPalette("echarts");
plot.setPalette("colorblind");
```

#### Seaborn 风格分组显示

```java
// 按颜色分组（自动分配颜色）
List<String> categories = Arrays.asList("A", "B", "A", "C", "B");
plot.line(x, y, categories);        // 每个类别自动分配不同颜色
plot.scatter(x, y, categories);     // 散点图也支持相同分组

// 多维分组（颜色 + 线条样式）
List<String> hue = Arrays.asList("Group1", "Group1", "Group2", "Group2");
List<String> lineStyle = Arrays.asList("solid", "dashed", "solid", "dashed");
plot.line(x, y, hue, lineStyle);   // 同时按颜色和线型分组
```

### 样式表达式语法

#### 颜色规范

| 符号| 颜色| 示例|
|---------------|--------------|----------------|
| `r` | 红色| `"r-"` |
| `g` | 绿色| `"g:"` |
| `b` | 蓝色| `"b--"` |
| `k` | 黑色| `"ko"` |
| `w` | 白色| `"w^"` |
| `y` | 黄色| `"y-"` |
| `c` | 青色| `"c--"` |
| `m` | 品红| `"ms"` |
| `C0-C9` | matplotlib颜色| `"C0-"`, `"C1:"` |
| `#RRGGBB` | 十六进制| `"#FF5733-"` |

#### 线条样式

| 符号| 样式| 描述|
|---------------|--------------|-------------------|
| `-` | solid | 实线|
| `--` | dashed | 虚线|
| `:` | dotted | 点线|
| `-.` | dashdot | 点划线|

#### 标记样式

| 符号| 标记| 描述|
|---------------|---------------|-------------------|
| `o` | circle | 圆形|
| `s` | square | 方形|
| `^` | triangle | 三角形|
| `v` | triangle | 下三角|
| `<` | triangle | 左三角|
| `>` | triangle | 右三角|
| `d` | diamond | 菱形|
| `*` | star | 星形|
| `+` | plus | 加号|
| `x` | cross | 叉号|
| `.` | point | 小点|

### 调色板系统

[ColorPalette](../../src/main/java/com/yishape/lab/math/plot/ColorPalette.java) 提供丰富的颜色管理功能，支持多种调色板、颜色操作和无障碍访问优化。

#### 内置调色板

| 名称| 描述| 颜色数量| 适用场景|
|-------------|-------------------|----------------------|-------------------|
| `matplotlib` | matplotlib 默认调色板，科学计算标准 | 10 | 科学计算、数据分析 |
| `echarts` | ECharts 默认调色板，现代Web风格 | 10 | Web应用、现代界面 |
| `seaborn` | Seaborn deep 调色板，统计可视化 | 10 | 统计图表、数据探索 |
| `muted` | Seaborn muted 调色板，柔和色调 | 10 | 学术报告、专业展示 |
| `pastel` | Seaborn pastel 调色板，柔和淡雅 | 10 | 清新设计、温和展示 |
| `colorblind` | 色盲友好调色板，无障碍访问 | 9 | 无障碍设计、通用展示 |
| `blues` | 蓝色单色调色板，专业商务 | 9 | 商务报告、专业展示 |
| `reds` | 红色单色调色板，警示醒目 | 9 | 警告数据、重要指标 |
| `greens` | 绿色单色调色板，自然环保 | 9 | 环保数据、健康指标 |

#### 调色板使用示例

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.PlotStyle;
import java.util.Arrays;

// 1. 基础调色板使用
IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5});
IVector<Double> y1 = Linalg.vector(new double[]{10, 20, 15, 30, 25});
IVector<Double> y2 = Linalg.vector(new double[]{5, 15, 10, 25, 20});

Plots.of(800, 600)
    .setPalette("matplotlib")
    .line(x, y1, "C0-")
    .line(x, y2, "C1--")
    .title("matplotlib 调色板")
    .show();

String color = ColorPalette.getColor("echarts", 2);
String[] gradient = ColorPalette.generateAdvancedGradient(
        "#FF6B6B", "#4ECDC4", 5, "ease-in-out");
Plots.of(400, 300)
    .line(x, y1, new PlotStyle().color(gradient[2]).marker("o"))
    .title("渐变取色示例")
    .show();
```

### 主题系统

二维入口：`Plots.of(..., "dark")`、`IPlot.theme(String)`、`IPlot.applyTheme(String)`。
注册自定义主题对象请用 `ThemeManager.registerCustomTheme(String, ThemeManager.Theme)`
或其绘图层孪生方法 `Plots.registerTheme(String, ThemeManager.Theme)`——两者均接受
**`ThemeManager.Theme`**。`IPlot` 本身**没有** `registerTheme`（三维有
`I3dPlot.registerTheme(String, ThemeManager.Theme)`）。
`IPlot.createGradientTheme(...)` / `IPlot.createMonochromeTheme(...)` 接受普通颜色字符串。

内置主题名常量见 [`ThemeManager`](../../src/main/java/com/yishape/lab/math/plot/ThemeManager.java)
（`THEME_DEFAULT` … `THEME_COLORBLIND`）。ECharts 侧扩展在可选 JAR
`yishape-plot-ext` 的类 `EchartsThemeManager` 中；JavaFX 侧为
`JavaFxThemeManager`（均在该可选 JAR，不在本仓库内）。

下表列出 **`ThemeManager` 实际识别的 `theme(String)` 名称**
（未知名称会告警并保留当前主题）。

> **警告**：本页早期版本曾列出额外主题名（`blue`、`green`、`red`、`purple`、
> `orange`），它们**不是** `ThemeManager` 常量。在 HEAD 上调用 `theme("blue")`
> 只会保留当前主题并输出告警，不会应用蓝色主题。可用替代是下表十一个名称，
> 或用 `createMonochromeTheme` / `createGradientTheme` 自建主题。

#### 内置主题列表

| 主题名称 | 风格特色 | 适用场景 | 背景色 | 主色调 |
|---------------------|-------------------------|-------------------|-------------------|----------------------|
| **default** | 经典默认风格，平衡美观与可读性 | 通用场景，适合大多数图表 | 白色 (#ffffff) | ECharts经典蓝绿色系 |
| **light** | 明亮清新，适合日间使用 | 报告、演示、日常分析 | 纯白 (#ffffff) | 柔和蓝绿色调 |
| **dark** | 深色护眼，现代科技感 | 夜间使用、科技展示 | 深灰 (#1e1e1e) | 明亮蓝绿色系 |
| **academic** | 学术风格，严谨专业 | 学术论文、研究报告 | 浅灰 (#fafafa) | 学术蓝绿色系 |
| **business** | 商务风格，现代专业 | 商业报告、企业展示 | 浅灰 (#f8fafc) | 商务蓝绿色系 |
| **minimal** | 极简风格，简洁清晰 | 简约设计、数据展示 | 纯白 (#ffffff) | 灰色系渐变 |
| **rainbow** | 彩虹风格，生动多彩 | 创意展示、艺术图表 | 近白 (#fefefe) | 彩虹色彩系列 |
| **vintage** | 复古风格，温暖经典 | 怀旧主题、经典展示 | 米色 (#f4f1de) | 复古暖色调 |
| **futuristic** | 未来风格，科技感强 | 科技展示、未来主题 | 深蓝黑 (#0f0f23) | 霓虹色彩系 |
| **seaborn** | Seaborn 统计风格调色 | 统计图表 | 浅色 | Seaborn deep 色系 |
| **colorblind** | 色盲友好 | 无障碍设计 | 浅色 | 色盲安全色系 |

#### 主题使用示例

```java
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotStyle;

IVector<Double> x = Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
IVector<Double> sales = Linalg.vector(new double[]{100, 120, 110, 140, 130, 160, 150, 180, 170, 200});
IVector<Double> profit = Linalg.vector(new double[]{20, 25, 22, 30, 28, 35, 32, 40, 38, 45});

// 深色主题
Plots.of(800, 600, "dark").line(x, sales).title("深色主题").xlabel("月份").ylabel("销售额").show();
Plots.of(800, 600, "academic").scatter(x, profit).title("学术风格利润分析").show();

// createGradientTheme 仅 JavaFX / ECharts 后端，见下方警告
Plots.of()
        .createGradientTheme("sunset", "#FF6B6B", "#4ECDC4", "#F8F9FA")
        .theme("sunset")
        .line(x, sales)
        .title("渐变注册主题 sunset")
        .show();

Plots.of(800, 600, "vintage")
        .line(x, sales, new PlotStyle().color("#FF6B6B").marker("o").lineWidth(2.5))
        .title("vintage + PlotStyle")
        .show();

for (String t : new String[] {"light", "dark", "academic", "business", "vintage", "futuristic"}) {
        Plots.of(400, 300, t).line(x, sales).title("主题: " + t).show();
}
```

> **警告**：`createGradientTheme` / `createMonochromeTheme` 在内置 SVG 后端上
> 会抛出 `UnsupportedOperationException`（各 8/8 次，确定性行为）。
> SVG 上实测可用的替代：命名主题
> `Plots.of(400, 300, "dark").line(x, y).saveAsSvg(...)`（已验证，写出
> 3831 字节 SVG），或显式 `PlotStyle().color(...)`。

## 性能特性

### 数据处理能力

- **大规模数据支持**: 支持处理大量数据点
- **内存优化**: 高效的数据结构设计
- **渲染性能**：JavaFX 与 ECharts 路径不同；三维 ECharts GL 走 WebGL

### 交互功能

- **缩放和平移**: 支持图表的缩放和平移操作
- **数据点悬停**: 鼠标悬停显示详细信息
- **图例交互**: 点击图例显示/隐藏数据系列
- **工具提示**: 丰富的工具提示信息

### 主题和样式

- **内置主题**: 支持多种内置主题
- **自定义样式**: 支持自定义颜色、字体等样式
- **响应式设计**: 支持不同屏幕尺寸的适配

## 最佳实践

### 数据准备

```java
// 确保数据质量
IVector<Double> data = Linalg.vector(new double[]{1, 2, 3, 4, 5});
if (data.length() == 0) {
    throw new IllegalArgumentException("数据不能为空");
}

// 处理缺失值
for (int i = 0; i < data.length(); i++) {
    if (Double.isNaN(data.get(i))) {
        data.set(i, 0.0); // 用0替换NaN值
    }
}
```

### 图表选择

```java
// 根据数据类型选择合适的图表
if (isTimeSeriesData(data)) {
    plot.line(x, y); // 时间序列数据使用线图
} else if (isCategoricalData(data)) {
    plot.bar(data); // 分类数据使用柱状图
} else if (isDistributionData(data)) {
    plot.hist(data, true); // 分布数据使用直方图
}
```

### 性能优化

```java
// 对于大数据集，考虑数据降采样
if (data.length() > 10000) {
    // IVector 没有 sample()；步长切片保留约 1000 个等距点
    data = data.slice(0, data.length(), Math.max(1, data.length() / 1000));
}

// 使用合适的数据结构
IVector<Double> optimizedData = data.copy(); // 避免不必要的数据复制
```

### 错误处理

```java
try {
    IPlot plot = Plots.of(800, 600);
    plot.line(x, y);
    plot.saveAsHtml("chart.html");
} catch (Exception e) {
    System.err.println("创建图表时出错: " + e.getMessage());
    // 处理错误情况
}
```

## 注意事项

1. **ECharts依赖**: 确保项目中包含 yishape-plot-ext 依赖
2. **浏览器兼容性**: 生成的HTML文件需要现代浏览器支持
3. **数据格式**: 确保输入数据格式正确，避免空值或无效值
4. **内存使用**: 对于大数据集，注意内存使用情况
5. **文件权限**: 确保有足够的文件写入权限

## 扩展性

可视化包设计支持扩展：

- **新图表类型**: 可以轻松添加新的图表类型
- **自定义主题**: 支持自定义主题和样式
- **插件系统**: 支持插件扩展功能
- **导出格式**: 支持更多导出格式（PNG、SVG等）

## 应用场景

### 数据分析

- 探索性数据分析
- 统计图表生成
- 数据分布可视化
- 小提琴图分析
- 箱线图统计

### 科学计算

- 函数图像绘制
- 实验结果可视化
- 数值计算展示

### 商业智能

- 仪表板创建
- 业务指标监控
- 报告图表生成

### 机器学习

- 模型性能可视化
- 特征重要性展示
- 训练过程监控
- 数据分布分析
- 模型对比评估

---

**数据可视化** - 让数据说话，让洞察更清晰！

## 示例

更完整的可运行示例见
[Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md)。

## 相关文档

- [Vector-Operations.md](Vector-Operations.md) — `Plots` 系列方法消费的 `IVector` 数据
- [Matrix-Operations.md](Matrix-Operations.md) — 热力图与网格的 `IMatrix` 输入
- [Statistics-Operations.md](Statistics-Operations.md) — 直方图 / 箱线图 / 小提琴图背后的分布
- [Signal-Processing.md](Signal-Processing.md) — 常用 `Plots.line` 绘制的时间序列信号
