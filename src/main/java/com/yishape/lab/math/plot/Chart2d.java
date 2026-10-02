package com.yishape.lab.math.plot;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;

import java.util.List;
import java.util.Map;

/**
 * 2D 图形绘制能力（IPlot 拆分后的绘图子接口）。
 * <p>2026-10-02：IPlot 曾是 70+ 方法的上帝接口；现拆为
 * {@link Chart2d}（本接口，画图）+ {@link ChartStyleConfig}（配置）+ {@link ChartExport}（导出）。
 * {@code IPlot} 同时继承三者，对既有调用方与实现方源码兼容。</p>
 */
public interface Chart2d {

    // ========== 基础笛卡尔 ==========
    IPlot line(IVector x, IVector y);
    IPlot line(IVector x);
    IPlot line(IVector x, IVector y, List<String> hue);
    IPlot line(IVector x, IVector y, List<String> hue, List<String> styleGroup);
    IPlot line(IVector x, IVector y, String styleString);
    IPlot line(IVector x, IVector y, PlotStyle style);
    IPlot line(IVector y, String styleString);
    IPlot line(IVector y, PlotStyle style);

    IPlot scatter(IVector x, IVector y);
    IPlot scatter(IVector x, IVector y, List<String> hue);
    IPlot scatter(IVector x, IVector y, String styleString);
    IPlot scatter(IVector x, IVector y, PlotStyle style);
    IPlot scatter(IVector x, IVector y, IVector sizes);

    /** 命名工厂：气泡图（避免 scatter(x,y,third) 三义重载）。 */
    default IPlot scatterBubble(IVector x, IVector y, IVector sizes) {
        return scatter(x, y, sizes);
    }
    /** 命名工厂：分组散点。 */
    default IPlot scatterGrouped(IVector x, IVector y, List<String> hue) {
        return scatter(x, y, hue);
    }

    IPlot area(IVector x, IVector y);
    IPlot step(IVector x, IVector y);
    IPlot errorbar(IVector x, IVector y, IVector yerr);
    IPlot lineWithSecondaryY(IVector x, IVector yLeft, IVector yRight);

    // ========== 柱状 / 饼 / 直方 ==========
    IPlot pie(IVector x);
    IPlot pie(IVector x, String styleString);
    IPlot pie(IVector x, PlotStyle style);
    IPlot pie(IVector x, List<String> labels, PlotStyle style);
    IPlot pie(IVector x, List<String> labels, String styleString);

    IPlot bar(IVector x);
    IPlot bar(List<String> xticks, IVector y);
    IPlot bar(IVector y, String styleString);
    IPlot bar(IVector y, PlotStyle style);
    IPlot bar(List<String> xticks, IVector y, List<String> hue);
    IPlot bar(IVector y, List<String> hue, PlotStyle style);
    IPlot bar(IVector y, List<String> hue, String styleString);

    default IPlot bar(IVector y, List<String> hue) {
        var is = com.yishape.lab.math.linalg.Linalg.range(y.length()).toIntArray();
        List<String> ts = new java.util.ArrayList<>();
        for (int i : is) {
            ts.add(com.yishape.lab.util.Messages.get("plot.bar.default_category", i + 1));
        }
        return bar(ts, y, hue);
    }

    /** 命名工厂：带类别刻度的分组柱状图。 */
    default IPlot barWithTicks(List<String> xticks, IVector y, List<String> hue) {
        return bar(xticks, y, hue);
    }

    IPlot barh(List<String> categories, IVector values);
    IPlot barStacked(List<String> categories, IMatrix values, List<String> layerNames);
    IPlot hist(IVector x, boolean fittingLine);
    IPlot hist(IVector x, boolean fittingLine, String styleString);
    IPlot hist(IVector x, boolean fittingLine, PlotStyle style);
    IPlot hist(IVector x, boolean fittingLine, PlotStyle style, Integer bins);

    // ========== 统计图 ==========
    IPlot boxplot(IVector data);
    IPlot boxplot(IVector data, List<String> labels);
    IPlot boxplot(IVector data, List<String> labels, String styleString);
    IPlot boxplot(IVector data, List<String> labels, PlotStyle style);
    IPlot violinplot(IVector data);
    IPlot violinplot(IVector data, String styleString);
    IPlot violinplot(IVector data, PlotStyle style);
    IPlot violinplot(IVector data, List<String> labels);
    IPlot violinplot(IVector data, List<String> labels, String styleString);
    IPlot violinplot(IVector data, List<String> labels, PlotStyle style);
    IPlot regplot(IVector x, IVector y);
    IPlot regplot(IVector x, IVector y, boolean confidenceBand);
    IPlot qqplot(IVector data);

    default IPlot kdeplot(IVector data) {
        return kdeplot(data, 256, 0);
    }
    IPlot kdeplot(IVector data, int gridPoints, double bandwidth);

    default IPlot pairplot(IMatrix data) {
        return pairplot(data, null, PairplotDiagonal.HIST);
    }
    IPlot pairplot(IMatrix data, List<String> columnNames, PairplotDiagonal diagonal);
    /** hue 分组 pairplot：散点格按组着色。 */
    default IPlot pairplot(IMatrix data, List<String> columnNames, PairplotDiagonal diagonal, List<String> hue) {
        return pairplot(data, columnNames, diagonal);
    }
    IPlot jointplot(IVector x, IVector y, JointplotMarginal marginal);
    /** kind="reg" 时叠加 OLS 拟合线。 */
    default IPlot jointplot(IVector x, IVector y, JointplotMarginal marginal, String kind) {
        return jointplot(x, y, marginal);
    }
    /** 非对称误差棒：yerrLo 为下侧额外半宽（可 null）。 */
    IPlot errorbar(IVector x, IVector y, IVector yerr, IVector yerrLo);
    /** 经验累积分布函数（ECDF）阶梯图。 */
    IPlot ecdfplot(IVector data);

    // ========== 金融 / 结构 ==========
    IPlot candlestick(IMatrix data);
    IPlot candlestick(IMatrix data, List<String> dates);
    IPlot candlestick(IMatrix data, List<String> dates, String styleString);
    IPlot candlestick(IMatrix data, List<String> dates, PlotStyle style);
    IPlot funnel(IVector data);
    IPlot funnel(IVector data, List<String> labels);
    IPlot funnel(IVector data, List<String> labels, String styleString);
    IPlot funnel(IVector data, List<String> labels, PlotStyle style);
    IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links, String styleString);
    IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links, PlotStyle style);
    IPlot sunburst(List<Map<String, Object>> data);
    IPlot sunburst(List<Map<String, Object>> data, String styleString);
    IPlot sunburst(List<Map<String, Object>> data, PlotStyle style);
    IPlot themeRiver(List<Map<String, Object>> data, List<String> categories);
    IPlot themeRiver(List<Map<String, Object>> data, List<String> categories, String styleString);
    IPlot themeRiver(List<Map<String, Object>> data, List<String> categories, PlotStyle style);
    IPlot tree(List<Map<String, Object>> data);
    IPlot tree(List<Map<String, Object>> data, String styleString);
    IPlot tree(List<Map<String, Object>> data, PlotStyle style);
    IPlot treemap(List<Map<String, Object>> data);
    IPlot treemap(List<Map<String, Object>> data, String styleString);
    IPlot treemap(List<Map<String, Object>> data, PlotStyle style);
    IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links);
    IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links, String styleString);
    IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links, PlotStyle style);
    IPlot parallel(IMatrix data, List<String> dimensions);
    IPlot parallel(IMatrix data, List<String> dimensions, String styleString);
    IPlot parallel(IMatrix data, List<String> dimensions, PlotStyle style);

    // ========== 矩阵 / 极坐标 / 仪表 ==========
    IPlot heatmap(IMatrix data);
    IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels);
    IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels, String styleString);
    IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels, PlotStyle style);
    IPlot radar(IVector data, List<String> indicators);
    IPlot radar(IVector data, List<String> indicators, String styleString);
    IPlot radar(IVector data, List<String> indicators, PlotStyle style);
    IPlot gauge(double value, double max, double min);
    IPlot gauge(double value, double max, double min, String styleString);
    IPlot gauge(double value, double max, double min, PlotStyle style);
    IPlot polarBar(IVector data, List<String> categories);
    IPlot polarBar(IVector data, List<String> categories, String styleString);
    IPlot polarBar(IVector data, List<String> categories, PlotStyle style);
    IPlot polarLine(IVector data, List<String> categories);
    IPlot polarLine(IVector data, List<String> categories, String styleString);
    IPlot polarLine(IVector data, List<String> categories, PlotStyle style);
    IPlot polarScatter(IVector data, List<String> categories);
    IPlot polarScatter(IVector data, List<String> categories, String styleString);
    IPlot polarScatter(IVector data, List<String> categories, PlotStyle style);

    // ========== 子图 ==========
    IPlot subplots(int rows, int cols);
    IPlot subplot(int row, int col);
}
