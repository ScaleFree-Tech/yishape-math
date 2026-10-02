package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.*;

/**
 * Q-Q plot SVG renderer - scatter plot against theoretical quantiles.
 */
public class SvgQqplotRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        @SuppressWarnings("unchecked")
        double[] sorted = series.extraData != null
            ? (double[]) series.extraData.get("sortedData") : null;

        if (sorted == null) {
            svg.text(50, 50, "Q-Q plot requires sorted data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        if (sorted.length == 0) {
            svg.text(50, 50, "Q-Q plot requires non-empty data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        if (sorted.length == 1) {
            // 单点：理论分位数跨度为 0，参考线退化——画占位而非 NaN 坐标
            svg.text(50, 50, "Q-Q plot requires at least 2 points")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cWidth = cRight - cLeft;
        double cHeight = cBottom - cTop;

        int n = sorted.length;
        double[] theoretical = new double[n];
        for (int i = 0; i < n; i++) {
            // Standard normal quantiles for the expected distribution
            theoretical[i] = quantileNormal((i + 0.5) / n);
        }

        double dataMin = sorted[0], dataMax = sorted[n - 1];
        double theoMin = theoretical[0], theoMax = theoretical[n - 1];

        // Draw grid
        int xTicks = Math.min(axisTickCount(config.width), 8);
        int yTicks = Math.min(axisTickCount(config.height), 8);
        svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
        for (int i = 0; i <= yTicks; i++) {
            double y = cTop + i * cHeight / yTicks;
            svg.line(cLeft, y, cRight, y).done();
        }
        for (int i = 0; i <= xTicks; i++) {
            double x = cLeft + i * cWidth / xTicks;
            svg.line(x, cTop, x, cBottom).done();
        }
        svg.gEnd();

        // Draw axes
        svg.line(cLeft, cBottom, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();

        // X axis ticks (theoretical quantiles)
        for (int i = 0; i <= xTicks; i++) {
            double x = cLeft + i * cWidth / xTicks;
            double val = theoMin + i * (theoMax - theoMin) / xTicks;
            svg.text(x, cBottom + 16, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(x, cBottom, x, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Y axis ticks (sample quantiles)
        for (int i = 0; i <= yTicks; i++) {
            double y = cBottom - i * cHeight / yTicks;
            double val = dataMin + i * (dataMax - dataMin) / yTicks;
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Axis labels
        String xLab = (config.xlabel != null && !config.xlabel.isEmpty()) ? config.xlabel : "Theoretical Quantiles";
        String yLab = (config.ylabel != null && !config.ylabel.isEmpty()) ? config.ylabel : "Sample Quantiles";
        svg.text(cLeft + cWidth / 2, config.height - 8, xLab)
           .textAnchor("middle").cssClass("axis-label").done();
        svg.text(14, cTop + cHeight / 2, yLab)
           .textAnchor("middle").cssClass("axis-label")
           .transform(String.format(java.util.Locale.US, "rotate(-90, 14, %.0f)", cTop + cHeight / 2)).done();

        // Draw diagonal reference line
        double refX1 = cLeft + (theoretical[0] - theoMin) / (theoMax - theoMin) * cWidth;
        double refY1 = cBottom - (sorted[0] - dataMin) / (dataMax - dataMin) * cHeight;
        double refX2 = cLeft + (theoretical[n - 1] - theoMin) / (theoMax - theoMin) * cWidth;
        double refY2 = cBottom - (sorted[n - 1] - dataMin) / (dataMax - dataMin) * cHeight;
        svg.line(refX1, refY1, refX2, refY2)
           .stroke("#94a3b8").strokeWidth(1.5).strokeDasharray("5,3").done();

        // Draw scatter points
        for (int i = 0; i < n; i++) {
            double px = cLeft + (theoretical[i] - theoMin) / (theoMax - theoMin) * cWidth;
            double py = cBottom - (sorted[i] - dataMin) / (dataMax - dataMin) * cHeight;
            svg.circle(px, py, 4).fill(resolveSeriesColor(series, 0)).done();
        }
    }

    // Standard normal quantile approximation (Abramowitz-Stegun approximation)
    private double quantileNormal(double p) {
        if (p <= 0) return -10;
        if (p >= 1) return 10;
        double sign = (p < 0.5) ? -1 : 1;
        double pp = (p < 0.5) ? p : 1 - p;
        double t = Math.sqrt(Math.log(1 / (pp * pp)));
        double c0 = 2.515517;
        double c1 = 0.802853;
        double c2 = 0.010328;
        double d1 = 1.432788;
        double d2 = 0.001353;
        double d3 = 0.000244;
        double z = t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t);
        return sign * z;
    }
}
