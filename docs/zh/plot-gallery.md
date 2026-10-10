# 绘图图库

[English](../en/plot-gallery.md) | **简体中文**

`Plots` 门面的紧凑配方图库——SVG 后端上最短可用的二维图表调用形态，
以及会导致编译失败或静默改变含义的陷阱。本页所有片段均已在库 HEAD 上
针对 SVG 后端编译并运行验证。

SVG 后端是默认后端，也是本库自带的唯一后端。`Plots.of()` / `Plots.of(w, h)`
声明返回 `IPlot`（默认后端运行时类 `com.yishape.lab.math.plot.svg.SvgPlot`）；
`Plots.ofSvg()` 返回 `SvgPlot`。推荐使用 `Plots.ofSvg(w, h)`——具体类型
`SvgPlot` 可解锁若干仅 SVG 支持的调优方法（见[导出与交互](#导出与交互)）。

## 目录

- [快速上手](#快速上手)
- [基础](#基础)
- [统计](#统计)
- [分组语法](#分组语法)
- [坐标与大数据](#坐标与大数据)
- [导出与交互](#导出与交互)
- [如实说明](#如实说明)
- [相关文档](#相关文档)

## 快速上手

一个完整可运行的类。保存为 `QuickStart.java`，把库加入 classpath 编译后运行——
它会写出 `line.svg` 并以退出码 0 结束。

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
        p.line(x, y).title("正弦").xlabel("x").ylabel("y").saveAsSvg("line.svg");
        System.out.println("done: line.svg");
    }
}
```

编译与运行（classpath 请按你的仓库路径调整）：

```bash
javac -cp target/classes:$SLF4J QuickStart.java
java  -cp .:target/classes:$SLF4J QuickStart   # 退出码 0，写出 line.svg
```

链式调用为 `line(...)` → `title(...)` → `xlabel(...)` → `ylabel(...)` →
`saveAsSvg(...)`。此处每一环都返回 `SvgPlot` —— 二参数重载 `line(x, y)` 与
`scatter(x, y)`、`title`/`xlabel`/`ylabel` 设置器以及 `saveAsSvg`/`saveAsPng`
在 `SvgPlot` 上都是协变返回，因此整条链始终保持 `SvgPlot` 类型，这也是
`p.scatter(x, y).maxScatterPoints(...)` 能编译的原因。`line`/`scatter` 的
hue / styleString / `PlotStyle` 重载声明返回 `IPlot`，`xscale`、`yscale`、
`legend`、`saveAsPdf` 亦然；一旦经过这些方法，链式类型降为 `IPlot`，
仅 SVG 支持的扩展方法即不可用。

## 基础

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(x, y).title("折线").xlabel("x").ylabel("y").saveAsSvg("line.svg");
```

`Plots.ofSvg(w, h)` 是推荐入口（返回 `SvgPlot`）。
`Plots.of()` / `Plots.of(w, h)` 返回 `IPlot`，底层同样是 SVG 实现，
基础图表调用行为完全一致。

公共构造函数 `new SvgPlot(w, h)` 同样合法，`Plots.ofSvg` 内部即委托它。
除非你确实需要不经工厂直接拿到 `SvgPlot` 类型局部变量，否则请优先使用工厂方法，
与其他 `Plots` 入口保持对称。

## 统计

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.boxplot(data).title("箱线图");
p.violinplot(data, labels);
p.hist(data, true);          // 直方图 + 可选拟合线
p.ecdfplot(data);            // 经验 CDF
p.regplot(x, y, true);       // OLS 拟合 + 95% t 分布置信带
p.qqplot(data);
```

> **警告 — `histogram` 与 `hist`：** 调用形态
> `IPlot p = Plots.ofSvg(...); p.histogram(data, fittingLine);` **无法**
> 编译。API 中不存在 `histogram(IVector, boolean)`。实测失败：
>
> ```
> error: cannot find symbol
>   method histogram(IVector,boolean)
>   location: variable p of type IPlot
> ```
>
> 可用替代（两者均已编译并运行验证）：
>
> - `p.hist(data, true)` —— `Chart2d.hist(IVector, boolean)`，`IPlot` 上可用。
>   布尔参数是 `fittingLine`。
> - 声明 `SvgPlot p = Plots.ofSvg(...)`，再用 `p.histogram(data)`（单参）
>   或 `p.histogram(data, bins)`（双参）。**双参重载的第二参数是
>   `int bins`，不是布尔值** —— `p.histogram(data, 12)` 表示 12 个分箱的直方图。

`regplot(x, y, true)` 绘制 OLS 均值响应 95% 置信带，基于自由度
`df = n - 2` 的双侧 t 分布（要求 `n >= 3`）。

## 分组语法

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.bar(xticks, y, hue);                       // hue = 垂直分组柱
p.scatter(x, y, hue);
p.pairplot(matrix, names, PairplotDiagonal.HIST, hue);
p.jointplot(x, y, JointplotMarginal.HIST, "reg");   // OLS 线 + t 置信带
p.facetGrid(2, 2, true, false);              // shareX=true, shareY=false
p.subplot(0, 0).line(x, y);
```

`hue` 是 `List<String>` 分组标签 —— `scatter`/`bar` 每个数据点一个标签，
`pairplot` 每个矩阵行一个。`PairplotDiagonal` 与 `JointplotMarginal`
是 `com.yishape.lab.math.plot` 中的枚举。

`facetGrid(rows, cols, shareX, shareY)` 开启分面布局；
`subplot(row, col)` 移动光标，随后的图表调用填充该格。
`facetGrid` 为**仅 SVG** 方法（见下方警告）。

## 坐标与大数据

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(tMillis, y).xscale(PlotAxisScale.TIME);   // 毫秒时间戳作时间轴
p.line(x, y).yscale(PlotAxisScale.LOG);          // 对数 Y 轴
p.heatmap(bigMatrix);                            // 自动块均值聚合
p.scatter(hugeX, hugeY).maxScatterPoints(2000);  // 像素桶降采样
```

时间轴：把 epoch 毫秒作为 `x` 传入并调用 `xscale(PlotAxisScale.TIME)`。

对数轴：非正值**不会被静默丢弃** —— 它们塌缩到坐标轴边缘（钳制到 `1e-300`），
并以 WARN 级别记录一条警告。请求对数轴前请检查数据范围。

`heatmap` 对大矩阵按块均值聚合，使 SVG 每个输出单元一个 `<rect>`，
而不是每个源单元一个（NaN 块被忽略）。

`maxScatterPoints(n)` 为散点系列设置像素桶降采样上限（默认 5000；
`<= 0` 取消上限）。该方法为**仅 SVG**。

## 导出与交互

```java
SvgPlot p = Plots.ofSvg(640, 400);
p.line(x, y);
p.saveAsSvg("a.svg");
p.saveAsPng("a.png");
p.saveAsPdf("a.pdf");
p.interactiveHtml(true).saveAsHtml("a.html");
String json = p.toJson();
```

`saveAsPdf` 先尝试 Batik `PDFTranscoder` 真矢量路径，不可用时回退为栅格化
（Batik/PDFBox）单页嵌入。在标准 Maven 依赖集下矢量分支从不触发：
`batik-transcoder` 1.17 不含 `org.apache.batik.transcoder.pdf.PDFTranscoder`，
因此每次 `saveAsPdf` 都嵌入栅格快照（实测 `a.pdf` = 13920 字节，含
`/Subtype /Image`）。矢量路径需要可选的 Batik `PDFTranscoder`，不在随库依赖集内。

`interactiveHtml(true)` 内联最小化的 tooltip + 滚轮缩放 JavaScript。
默认（`false`）输出严格 CSP 的静态页，不含内联脚本。

> **警告 — 仅 SVG 方法：** `facetGrid(rows, cols, shareX, shareY)`、
> `maxScatterPoints(int)`、`interactiveHtml(boolean)` 以及
> `histogram(...)` 各重载定义在 `SvgPlot` 上，不在 `IPlot` 上。
> 若局部变量声明为 `IPlot p = Plots.ofSvg(...)`，这些调用无法编译。
> 请改为声明 `SvgPlot p = Plots.ofSvg(640, 400);`。已验证可用的序列：
>
> ```java
> SvgPlot p = Plots.ofSvg(640, 400);
> p.hist(data, true);
> p.facetGrid(2, 2, true, false);
> p.maxScatterPoints(2000);
> p.interactiveHtml(true);
> ```

## 如实说明

在库 HEAD 的 SVG 后端上实测（编译 + 运行探针）：

| 调用 | 实测行为 |
|------|----------|
| `p.toJson()` | 在 SVG 后端**可用**。返回 `ChartSpec` JSON 对象（单系列折线图实测负载长度 2061 字符）。旧笔记称其抛出 `UnsupportedOperationException`；`ChartExport` 接口 Javadoc 已过时，与 `SvgPlot.toJson()` 实现不符——后者委托 `ChartSpec.from(this).toJson()`。 |
| `p.saveAsPdf(f)` | 栅格 PDF 嵌入（实测 13920 字节，含 `/Subtype /Image`）。矢量分支需要可选的 Batik `PDFTranscoder`，`batik-transcoder` 1.17 不含。 |
| `Plots.of()` | 默认后端为 SVG。实测运行时类 `com.yishape.lab.math.plot.svg.SvgPlot`。 |
| `Plots.ofEcharts()` | 需要可选构件 `com.yishape.lab:yishape-plot-ext`。缺失时抛出：`PlotException: Plot backend Echarts requires optional library yishape-plot-ext ...` |
| `Plots.ofJavaFx()` | 需要可选构件 `com.yishape.lab:yishape-plot-ext`。缺失时抛出：`PlotException: Plot backend JavaFx requires optional library yishape-plot-ext ...` |

空图导出：`saveAsPdf`、`toBase64Png` 及相关导出路径在空图上抛出
`PlotException`，而不是写出空白文件。

项目在 `private_docs/` 下保存内部能力矩阵与路线图笔记。
这些内容不随库发布，本指南不提供其链接。

## 相关文档

- [Visualization-Plotting.md](Visualization-Plotting.md) —— `Plots` 门面完整参考（主题、样式、3D）
- [Visualization-Plotting-Examples.md](examples/Visualization-Plotting-Examples.md) —— 更长的完整示例
