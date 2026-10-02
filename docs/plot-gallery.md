# plot 图库（gallery）

> 入口：`Plots.ofSvg()` 或 `new SvgPlot(w,h)`。以下为最小可运行片段（Java 25）。

## 基础

```java
IPlot p = Plots.ofSvg(640, 400);
p.line(x, y).title("折线").xlabel("x").ylabel("y").saveAsSvg("line.svg");
```

## 统计

```java
p.boxplot(data).title("箱线图");
p.violinplot(data, labels);
p.histogram(data, fittingLine);
p.ecdfplot(data);                          // T7
p.regplot(x, y, true);                     // t 分布置信带
p.qqplot(data);
```

## 分组 / 语法

```java
p.bar(xticks, y, hue);                     // hue 垂直分组柱
p.scatter(x, y, hue);
p.pairplot(matrix, names, PairplotDiagonal.HIST, hue);  // T6
p.jointplot(x, y, JointplotMarginal.HIST, "reg");       // T6
p.facetGrid(2, 2, true, false);            // T5 sharex
p.subplot(0, 0).line(x, y);
```

## 坐标 / 大数据

```java
p.line(tMillis, y).xscale(PlotAxisScale.TIME);   // T2 时间轴
p.line(x, y).yscale(PlotAxisScale.LOG);          // 非正 Y 丢弃并标注
p.heatmap(bigMatrix);                            // T3 自动块均值聚合
p.scatter(hugeX, hugeY).maxScatterPoints(2000);  // 像素桶降采样
```

## 导出 / 交互

```java
p.saveAsSvg("a.svg");
p.saveAsPng("a.png");
p.saveAsPdf("a.pdf");                      // T10 矢量优先，失败回退栅格
p.interactiveHtml(true).saveAsHtml("a.html"); // T4 tooltip+缩放（默认严格 CSP）
p.toJson();                                // T1 ChartSpec JSON
```

## 设计文档

- 能力矩阵与历史：`private_docs/Plot-Seaborn-Extensions.md`（已对齐实现）
- 修复追踪：`private_docs/2026.10.2/plot-audit-fixes-2026-10-02.md`
- 世界级路线图：`private_docs/2026.10.2/plot-world-class-roadmap.md`
