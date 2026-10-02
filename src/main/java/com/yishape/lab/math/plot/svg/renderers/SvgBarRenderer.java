package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.RereSvgBuilder;

import java.util.ArrayList;
import java.util.List;

/**
 * 柱状图SVG渲染器（支持普通柱状图、分组柱状图、堆叠柱状图、横向柱状图）。
 */
public class SvgBarRenderer extends AbstractSvgChartRenderer {

    @Override
    public String renderMulti(List<SeriesData> dataList, ChartConfig config, String theme) {
        if (dataList.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        this.svg = new RereSvgBuilder(sb);
        buildHeader(sb, config);
        themeManager = new ThemeManager(theme);
        applyTheme(themeManager);
        renderBackground(config);
        renderTitle(config);
        renderMultiSeries(sb, dataList, config, themeManager);
        renderLegend(dataList, config, themeManager);
        buildFooter(sb);
        return sb.toString();
    }

    private void renderMultiSeries(StringBuilder sb, List<SeriesData> dataList,
                                  ChartConfig config, ThemeManager themeManager) {
        if (dataList.isEmpty()) return;
        boolean horizontal = Boolean.TRUE.equals(dataList.get(0).extraData.get("horizontal"));
        boolean stacked = Boolean.TRUE.equals(dataList.get(0).extraData.get("stacked"));
        boolean grouped = dataList.size() > 1;

        double maxValue = Double.NEGATIVE_INFINITY;
        if (stacked) {
            // For stacked bars, compute max as sum of all stacks at any position
            int n = dataList.get(0).y.length();
            for (int i = 0; i < n; i++) {
                double sum = 0;
                for (SeriesData s : dataList) sum += s.y.get(i);
                maxValue = Math.max(maxValue, sum);
            }
        } else {
            for (SeriesData s : dataList) {
                if (s.y == null) continue;
                for (int i = 0; i < s.y.length(); i++) maxValue = Math.max(maxValue, s.y.get(i));
            }
        }
        if (!Double.isFinite(maxValue) || maxValue <= 0) maxValue = 1;
        double yMax = maxValue <= 0 ? maxValue * 1.1 : Math.max(maxValue * 1.1, 0.1);

        double cLeft = config.paddingLeft;
        double cBottom = config.height - config.paddingBottom;
        double cTop = config.paddingTop;
        double chartWidth = config.width - cLeft - config.paddingRight;
        double chartHeight = cBottom - cTop;

        if (horizontal) {
            drawHorizontalBarAxes(chartWidth, chartHeight, cLeft, cTop, cBottom, yMax);
            renderHorizontalBars(dataList.get(0), config, chartWidth, chartHeight, cLeft, cBottom, yMax);
            appendAxisTitleLabels(config);
            return;
        }

        // Grid lines
        int yTicks = 5;
        svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
        for (int i = 0; i <= yTicks; i++) {
            double y = cBottom - i * chartHeight / yTicks;
            svg.line(cLeft, y, config.width - config.paddingRight, y).done();
        }
        svg.gEnd();

        // Y axis
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();
        // X axis
        svg.line(cLeft, cBottom, config.width - config.paddingRight, cBottom)
           .stroke(axisColor).strokeWidth(1).done();

        // Y-axis tick labels（LOOP8：NiceTicks 1-2-5，曾线性等分产生 1.1/2.2 类刻度）
        double[] yTickVals = com.yishape.lab.math.plot.svg.NiceTicks.linear(0, yMax, yTicks);
        for (double val : yTickVals) {
            double y = cBottom - (yMax > 0 ? val / yMax : 0) * chartHeight;
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }

        if (stacked) {
            renderStackedBars(dataList, config, chartWidth, chartHeight, cLeft, cBottom, yMax);
        } else if (grouped) {
            renderGroupedBars(dataList, config, chartWidth, chartHeight, cLeft, cBottom, yMax);
        } else {
            renderSimpleBars(dataList.get(0), config, chartWidth, chartHeight, cLeft, cBottom, yMax);
        }
        appendAxisTitleLabels(config);
    }

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        List<SeriesData> data = new ArrayList<>();
        data.add(series);
        renderMultiSeries(sb, data, config, themeManager);
    }

    private void renderSimpleBars(SeriesData s, ChartConfig config,
                                  double chartWidth, double chartHeight,
                                  double cLeft, double cBottom, double yMax) {
        if (s.y == null) return;
        int n = s.y.length();
        double barWidth = chartWidth / n * 0.8;
        // LOOP2：styleString/PlotStyle 显式色覆盖首柱；无显式色时保持色板轮询
        String styleColor = resolveSeriesColor(s, 0);
        boolean hasExplicitStyle = s.style != null && s.style.getColor() != null
                && !s.style.getColor().isEmpty();
        for (int i = 0; i < n; i++) {
            double val = s.y.get(i);
            double barHeight = yMax != 0 ? (val / yMax) * chartHeight : 0;
            double x = cLeft + i * (chartWidth / n) + (chartWidth / n - barWidth) / 2;
            double y = cBottom - barHeight;
            String color = (hasExplicitStyle && i == 0) ? styleColor
                    : colorPalette[i % colorPalette.length];
            svg.rect(x, y, barWidth, barHeight).fill(color).stroke(axisColor).strokeWidth(0.8).done();
            drawCategoryLabel(s.labels, i, cLeft + i * (chartWidth / n) + (chartWidth / n) / 2, cBottom);
        }
    }

    private void renderGroupedBars(List<SeriesData> data,
                                   ChartConfig config, double chartWidth, double chartHeight,
                                   double cLeft, double cBottom, double yMax) {
        int groups = data.size();
        int n = data.get(0).y.length();
        double groupWidth = chartWidth / n * 0.85;
        double barWidth = groupWidth / groups * 0.85;
        for (int gi = 0; gi < groups; gi++) {
            SeriesData s = data.get(gi);
            for (int i = 0; i < n && i < s.y.length(); i++) {
                double val = s.y.get(i);
                double barHeight = yMax != 0 ? (val / yMax) * chartHeight : 0;
                double x = cLeft + i * groupWidth + gi * barWidth + (groupWidth - groups * barWidth) / 2;
                double y = cBottom - barHeight;
                String color = colorPalette[gi % colorPalette.length];
                svg.rect(x, y, barWidth, barHeight).fill(color).stroke(axisColor).strokeWidth(0.7).done();
            }
        }
        // 类别标签取第一组的 labels（组间共用 X 类别）
        SeriesData first = data.get(0);
        for (int i = 0; i < n; i++) {
            drawCategoryLabel(first.labels, i, cLeft + i * groupWidth + groupWidth / 2, cBottom);
        }
    }

    private void renderStackedBars(List<SeriesData> data,
                                    ChartConfig config, double chartWidth, double chartHeight,
                                    double cLeft, double cBottom, double yMax) {
        int n = data.get(0).y.length();
        double barWidth = chartWidth / n * 0.85;
        for (int i = 0; i < n; i++) {
            double stackTop = cBottom;
            for (int si = 0; si < data.size(); si++) { // 索引循环替代 indexOf（O(n²) 且依赖 equals）
                SeriesData s = data.get(si);
                if (i >= s.y.length()) continue;
                double val = s.y.get(i);
                double barHeight = yMax != 0 ? (val / yMax) * chartHeight : 0;
                double y = stackTop - barHeight;
                String color = colorPalette[si % colorPalette.length];
                svg.rect(cLeft + i * barWidth + barWidth * 0.075, y, barWidth * 0.85, barHeight)
                   .fill(color).stroke(axisColor).strokeWidth(0.7).done();
                stackTop = y;
            }
            drawCategoryLabel(data.get(0).labels, i, cLeft + i * barWidth + barWidth / 2, cBottom);
        }
    }

    /** 垂直柱图类别标签（曾完全不绘制 → 用户无法分辨柱子含义） */
    private void drawCategoryLabel(List<String> labels, int i, double cx, double cBottom) {
        if (labels == null || i >= labels.size() || labels.get(i) == null) return;
        svg.text(cx, cBottom + 16, labels.get(i))
           .textAnchor("middle").cssClass("tick-label").done();
    }

    /** 横向柱图：数值在 X 方向，刻度与网格画在底部 X 轴（不再把数值刻度画在左侧 Y 轴）。 */
    private void drawHorizontalBarAxes(double chartWidth, double chartHeight,
                                       double cLeft, double cTop, double cBottom, double yMax) {
        int xTicks = 5;
        svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
        for (int i = 0; i <= xTicks; i++) {
            double xx = cLeft + i * chartWidth / xTicks;
            svg.line(xx, cTop, xx, cBottom).done();
        }
        svg.gEnd();
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cBottom, cLeft + chartWidth, cBottom).stroke(axisColor).strokeWidth(1).done();
        for (int i = 0; i <= xTicks; i++) {
            double val = yMax * i / xTicks;
            double xx = cLeft + i * chartWidth / xTicks;
            svg.text(xx, cBottom + 16, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(xx, cBottom, xx, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }
    }

    private void renderHorizontalBars(SeriesData s, ChartConfig config,
                                      double chartWidth, double chartHeight,
                                      double cLeft, double cBottom, double yMax) {
        int n = s.y.length();
        double barHeight = chartHeight / n * 0.8;
        for (int i = 0; i < n; i++) {
            double val = s.y.get(i);
            double barWidth = (val / yMax) * chartWidth;
            double y = cBottom - (i + 0.5) * (chartHeight / n) - barHeight / 2;
            String color = colorPalette[i % colorPalette.length];
            svg.rect(cLeft, y, barWidth, barHeight).fill(color).stroke(axisColor).strokeWidth(0.8).done();
            if (s.labels != null && i < s.labels.size()) {
                svg.text(cLeft - 8, y + barHeight / 2 + 4, s.labels.get(i))
                   .textAnchor("end").cssClass("tick-label").fontSize(10).done();
            }
        }
    }
}
