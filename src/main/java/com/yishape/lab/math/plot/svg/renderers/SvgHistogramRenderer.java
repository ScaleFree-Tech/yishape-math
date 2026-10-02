package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.Locale;

/**
 * 直方图SVG渲染器（支持KDE拟合曲线）。
 */
public class SvgHistogramRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                    ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;
        IVector<Double> yData = series.y;

        // ── 数据范围 & bins ─────────────────────────────────
        int bins = Math.min(20, (int) Math.sqrt(yData.length()));
        Integer binsOverride = null;
        if (series.extraData != null) {
            Object binsObj = series.extraData.get("bins");
            if (binsObj instanceof Integer) {
                binsOverride = (Integer) binsObj;
            }
        }
        if (binsOverride != null && binsOverride > 0) bins = Math.min(binsOverride, 500);
        if (yData == null || yData.length() == 0) return;
        double min = Double.MAX_VALUE, max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < yData.length(); i++) {
            double v = yData.get(i);
            if (v < min) min = v;
            if (v > max) max = v;
        }
        if (config.axisLockX != null && config.axisLockX.length == 2) {
            min = config.axisLockX[0];
            max = config.axisLockX[1];
            if (max <= min) {
                max = min + 1;
            }
        } else if (max <= min) {
            max = min + 1;
        }
        double binWidth = (max - min) / bins;

        int[] counts = new int[bins];
        for (int i = 0; i < yData.length(); i++) {
            double value = yData.get(i);
            int binIndex = (int) Math.min((value - min) / binWidth, bins - 1);
            binIndex = Math.max(0, binIndex);
            counts[binIndex]++;
        }
        double maxCount = 0;
        for (int c : counts) if (c > maxCount) maxCount = c;

        // ── 布局参数 ────────────────────────────────────────
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double chartWidth = cRight - cLeft;
        double chartHeight = cBottom - cTop;
        double barWidth = chartWidth / bins * 0.95;

        // ── 坐标轴（X 与 JavaFX 直方图一致：数据 min..max；Y 为频数）────────
        double yTop = maxCount * 1.05;
        drawAxes(config, min, max, 0, yTop, config.xlabel, config.ylabel);

        // ── 颜色 ───────────────────────────────────────────
        String primary = colorPalette != null && colorPalette.length > 0 ? colorPalette[0] : "#5470c6";

        // Bars：柱高必须与 Y 轴同一比例（曾用 0.9 系数，读数系统性偏低 ~5.5%）
        svg.g().fill(primary).stroke(textColor).strokeWidth(0.8).open();
        double yScale = yTop > 0 ? chartHeight / yTop : 0;
        for (int i = 0; i < bins; i++) {
            double barHeight = counts[i] * yScale;
            double x = cLeft + i * (chartWidth / bins);
            double y = cBottom - barHeight;
            svg.rect(x, y, barWidth, barHeight).done();
        }
        svg.gEnd();

        // ── KDE拟合曲线 ─────────────────────────────────────
        Boolean fittingLine = null;
        if (series.extraData != null) {
            Object fl = series.extraData.get("fittingLine");
            if (fl instanceof Boolean) {
                fittingLine = (Boolean) fl;
            }
        }
        if (fittingLine != null && fittingLine) {
            drawKdeCurve(yData, min, max, config, chartHeight, maxCount);
        }
    }

    private void drawKdeCurve(IVector<Double> data,
                              double min, double max,
                              ChartConfig config, double chartHeight, double maxCount) {
        int numPoints = 200;
        double std = calculateStd(data);
        double iqr = calculateIQR(data);
        double bandwidth = 0.9 * Math.min(std, iqr / 1.34) * Math.pow(data.length(), -0.2);
        if (!(bandwidth > 0) || Double.isNaN(bandwidth)) {
            double span = max - min;
            bandwidth = span > 0 ? span / 20 : Math.max(1e-8, Math.abs(max) * 1e-6 + 1e-8);
        }

        double[] kdeValues = new double[numPoints];
        double maxKde = 0;
        double normFactor = 1.0 / (Math.sqrt(2 * Math.PI) * data.length() * bandwidth);
        for (int i = 0; i < numPoints; i++) {
            double x = min + (max - min) * i / (numPoints - 1);
            double kde = 0;
            for (int j = 0; j < data.length(); j++) {
                double u = (x - data.get(j)) / bandwidth;
                kde += Math.exp(-0.5 * u * u);
            }
            kde *= normFactor;
            kdeValues[i] = kde;
            if (kde > maxKde) maxKde = kde;
        }

        double baselineY = config.height - config.paddingBottom;
        double targetHeight = chartHeight * 0.54;
        double scaleFactor = maxKde > 0 ? targetHeight / maxKde : 0;
        double chartWidth = config.width - config.paddingLeft - config.paddingRight;

        // Area fill
        String accent = colorPalette != null && colorPalette.length > 1
            ? colorPalette[1] : "#dd8452";
        StringBuilder polyPts = new StringBuilder();
        polyPts.append(String.format(Locale.US, "%.1f,%.1f", config.paddingLeft + 0.0, baselineY));
        for (int i = 0; i < numPoints; i++) {
            double x = min + (max - min) * i / (numPoints - 1);
            double px = config.paddingLeft + (x - min) / (max - min) * chartWidth;
            double py = baselineY - kdeValues[i] * scaleFactor;
            polyPts.append(String.format(Locale.US, " %.1f,%.1f", px, py));
        }
        polyPts.append(String.format(Locale.US, " %.1f,%.1f", config.paddingLeft + chartWidth, baselineY));
        svg.polygon(polyPts.toString()).fill(accent).opacity(0.24).done();

        // Contour line
        StringBuilder linePts = new StringBuilder();
        for (int i = 0; i < numPoints; i++) {
            double x = min + (max - min) * i / (numPoints - 1);
            double px = config.paddingLeft + (x - min) / (max - min) * chartWidth;
            double py = baselineY - kdeValues[i] * scaleFactor;
            if (i > 0) linePts.append(" ");
            linePts.append(String.format(Locale.US, "%.1f,%.1f", px, py));
        }
        svg.polyline(linePts.toString()).fill("none").stroke(accent).strokeWidth(2.2).done();
    }

    private double calculateStd(IVector<Double> data) {
        double mean = 0;
        for (int i = 0; i < data.length(); i++) mean += data.get(i);
        mean /= data.length();
        double variance = 0;
        for (int i = 0; i < data.length(); i++) {
            double d = data.get(i) - mean;
            variance += d * d;
        }
        variance /= data.length();
        return Math.sqrt(variance);
    }

    private double calculateIQR(IVector<Double> data) {
        double[] sorted = new double[data.length()];
        for (int i = 0; i < data.length(); i++) sorted[i] = data.get(i);
        java.util.Arrays.sort(sorted);
        return quantileLinear(sorted, 0.75) - quantileLinear(sorted, 0.25);
    }
}
