package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

/**
 * 箱线图SVG渲染器：seaborn风格（1.5×IQR须、whisker caps、离群点）。
 */
public class SvgBoxplotRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                    ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;
        IVector<Double> yData = series.y;

        // ── 数据预处理 ──────────────────────────────────────
        double[] sorted = new double[yData.length()];
        for (int i = 0; i < yData.length(); i++) sorted[i] = yData.get(i);
        java.util.Arrays.sort(sorted);

        double dataMin = sorted[0];
        double dataMax = sorted[sorted.length - 1];
        double q1 = quantileLinear(sorted, 0.25);
        double median = quantileLinear(sorted, 0.50);
        double q3 = quantileLinear(sorted, 0.75);
        double iqr = q3 - q1;

        // 1.5×IQR 须边界
        double whiskerLo = Math.max(dataMin, q1 - 1.5 * iqr);
        double whiskerHi = Math.min(dataMax, q3 + 1.5 * iqr);

        // 显示范围（须跨度 × padding）
        double whiskerRange = whiskerHi - whiskerLo;
        double displayMin = whiskerLo - whiskerRange * 0.08;
        double displayMax = whiskerHi + whiskerRange * 0.08;

        // ── 布局参数 ────────────────────────────────────────
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cBottom = config.height - config.paddingBottom;
        double cTop = config.paddingTop;
        double chartWidth = cRight - cLeft;
        double chartHeight = cBottom - cTop;

        double boxWidth = Math.min(80, chartWidth / 3.5);
        double centerX = cLeft + chartWidth / 2.0;

        double boxTopY = dataToY(config, q3, displayMin, displayMax);
        double boxBotY = dataToY(config, q1, displayMin, displayMax);
        double medianY = dataToY(config, median, displayMin, displayMax);
        double whiskerTopY = dataToY(config, whiskerHi, displayMin, displayMax);
        double whiskerBotY = dataToY(config, whiskerLo, displayMin, displayMax);

        // ── 坐标轴 ─────────────────────────────────────────
        drawYAxisCartesianFrame(config, displayMin, displayMax);

        // ── 颜色 ───────────────────────────────────────────
        String primary = colorPalette != null && colorPalette.length > 0 ? colorPalette[0] : "#5470c6";
        String boxFill = hexWithAlpha(primary, 0.28);
        String boxStroke = primary;

        // Whisker lines (vertical from whisker end to box)
        svg.g().stroke(boxStroke).strokeWidth(1.5).fill("none").open();
        svg.line(centerX, whiskerTopY, centerX, boxTopY).done();
        svg.line(centerX, boxBotY, centerX, whiskerBotY).done();
        svg.gEnd();

        // Whisker caps (short horizontal lines)
        double capSpan = boxWidth * 0.32;
        svg.g().stroke(boxStroke).strokeWidth(1.5).fill("none").open();
        svg.line(centerX - capSpan, whiskerTopY, centerX + capSpan, whiskerTopY).done();
        svg.line(centerX - capSpan, whiskerBotY, centerX + capSpan, whiskerBotY).done();
        svg.gEnd();

        // Box body
        double boxHeight = boxBotY - boxTopY;
        svg.rect(centerX - boxWidth / 2, boxTopY, boxWidth, boxHeight)
           .fill(boxFill).stroke(boxStroke).strokeWidth(1.8).done();

        // Median line
        svg.line(centerX - boxWidth / 2, medianY, centerX + boxWidth / 2, medianY)
           .stroke(boxStroke).strokeWidth(2).done();

        // Outliers
        svg.g().fill(primary).opacity(0.55).open();
        for (double v : sorted) {
            if (v < whiskerLo || v > whiskerHi) {
                double py = dataToY(config, v, displayMin, displayMax);
                svg.circle(centerX, py, 4).done();
            }
        }
        svg.gEnd();

        // X-axis label
        if (series.labels != null && !series.labels.isEmpty()) {
            svg.text(centerX, config.height - config.paddingBottom + 34, series.labels.get(0))
               .textAnchor("middle").cssClass("tick-label").done();
        }
        appendAxisTitleLabels(config);
    }

    private String hexWithAlpha(String hex, double alpha) {
        // SVG不支持透明hex，改用 rgba() 或在渲染时直接用带透明度的颜色
        // 这里直接返回填充色（透明度通过opacity属性实现）
        return hex;
    }
}
