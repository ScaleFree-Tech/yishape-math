package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

/**
 * Jointplot SVG renderer - scatter plot with marginal histograms.
 */
public class SvgJointplotRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        double[] xData = series.extraData != null
            ? (double[]) series.extraData.get("xData") : null;
        double[] yData = series.extraData != null
            ? (double[]) series.extraData.get("yData") : null;
        if (xData == null || yData == null) {
            svg.text(50, 50, "Jointplot requires x and y data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        String marginal = series.extraData != null
            ? (String) series.extraData.getOrDefault("marginal", "hist") : "hist";
        boolean useKde = "kde".equalsIgnoreCase(marginal);

        double marginTop = config.paddingTop;
        double marginBottom = config.paddingBottom;
        double marginLeft = config.paddingLeft;
        double marginRight = config.paddingRight;
        double marginalSize = Math.min(config.width, config.height) / 5;
        marginalSize = Math.max(marginalSize, 60);

        double scatterW = config.width - marginLeft - marginRight - marginalSize;
        double scatterH = config.height - marginTop - marginBottom - marginalSize;
        double scatterX = marginLeft;
        double scatterY = marginTop;

        double xMin = min(xData), xMax = max(xData);
        double yMin = min(yData), yMax = max(yData);
        double xRange = xMax - xMin, yRange = yMax - yMin;
        if (xRange == 0) xRange = 1;
        if (yRange == 0) yRange = 1;

        double[] xp = padRange(xMin, xMax);
        double[] yp = padRange(yMin, yMax);
        double xMinP = xp[0], xMaxP = xp[1], yMinP = yp[0], yMaxP = yp[1];
        double xRangeP = xMaxP - xMinP;
        double yRangeP = yMaxP - yMinP;
        if (xRangeP == 0) xRangeP = 1;
        if (yRangeP == 0) yRangeP = 1;

        double pad = 5;
        String regStroke = colorPalette[0];
        boolean dense = xData.length > 2000;

        // Draw scatter points（大数据按 maxScatterPoints 像素桶降采样，防 DOM 爆炸）
        int limit = config.maxScatterPoints;
        int nPts = xData.length;
        double pointR = dense ? 2 : 3;
        if (limit > 0 && nPts > limit) {
            java.util.HashSet<Long> seen = new java.util.HashSet<>();
            for (int i = 0; i < nPts; i++) {
                double px = scatterX + pad + (xData[i] - xMinP) / xRangeP * (scatterW - 2 * pad);
                double py = scatterY + pad + (yMaxP - yData[i]) / yRangeP * (scatterH - 2 * pad);
                long key = ((long) Math.round(px) << 21) ^ (Math.round(py) & 0x1FFFFFL);
                if (seen.add(key)) {
                    svg.circle(px, py, pointR).fill(colorPalette[0]).opacity(0.5).done();
                }
            }
        } else {
            for (int i = 0; i < nPts; i++) {
                double px = scatterX + pad + (xData[i] - xMinP) / xRangeP * (scatterW - 2 * pad);
                double py = scatterY + pad + (yMaxP - yData[i]) / yRangeP * (scatterH - 2 * pad);
                svg.circle(px, py, pointR).fill(colorPalette[0]).opacity(0.5).done();
            }
        }

        // kind=reg：OLS 拟合线 + t 置信带
        if (series.extraData != null && series.extraData.get("regSlope") instanceof Number) {
            double slope = ((Number) series.extraData.get("regSlope")).doubleValue();
            double icept = series.extraData.get("regIntercept") instanceof Number
                    ? ((Number) series.extraData.get("regIntercept")).doubleValue() : 0.0;
            // 置信带多边形
            if (series.extraData.get("regBandX") instanceof double[]
                    && series.extraData.get("regBandLo") instanceof double[]
                    && series.extraData.get("regBandHi") instanceof double[]) {
                double[] bx = (double[]) series.extraData.get("regBandX");
                double[] blo = (double[]) series.extraData.get("regBandLo");
                double[] bhi = (double[]) series.extraData.get("regBandHi");
                StringBuilder band = new StringBuilder();
                for (int i = 0; i < bx.length; i++) {
                    double px = scatterX + pad + (bx[i] - xMinP) / xRangeP * (scatterW - 2 * pad);
                    double py = scatterY + pad + (yMaxP - bhi[i]) / yRangeP * (scatterH - 2 * pad);
                    band.append(i == 0 ? "M" : "L").append(px).append(',').append(py);
                }
                for (int i = bx.length - 1; i >= 0; i--) {
                    double px = scatterX + pad + (bx[i] - xMinP) / xRangeP * (scatterW - 2 * pad);
                    double py = scatterY + pad + (yMaxP - blo[i]) / yRangeP * (scatterH - 2 * pad);
                    band.append('L').append(px).append(',').append(py);
                }
                band.append('Z');
                svg.path(band.toString()).fill(regStroke).opacity(0.2).done();
            }
            double x0 = xMinP;
            double x1 = xMaxP;
            double y0 = slope * x0 + icept;
            double y1 = slope * x1 + icept;
            double px0 = scatterX + pad + (x0 - xMinP) / xRangeP * (scatterW - 2 * pad);
            double py0 = scatterY + pad + (yMaxP - y0) / yRangeP * (scatterH - 2 * pad);
            double px1 = scatterX + pad + (x1 - xMinP) / xRangeP * (scatterW - 2 * pad);
            double py1 = scatterY + pad + (yMaxP - y1) / yRangeP * (scatterH - 2 * pad);
            svg.line(px0, py0, px1, py1).stroke(regStroke).strokeWidth(2)
               .strokeDasharray("6,3").done();
        }

        drawInnerBox(scatterX, scatterY, scatterX + scatterW, scatterY + scatterH,
            xMinP, xMaxP, yMinP, yMaxP, 4, 4, true);

        String jointColor = resolveSeriesColor(series, 0);
        if (useKde) {
            drawMarginalKdeFromArrays(series, "kdeXGrid", "kdeXDensity", true,
                scatterX, scatterY, scatterW, scatterH, marginalSize, xMinP, xMaxP, xRangeP, pad, jointColor);
            drawMarginalKdeFromArrays(series, "kdeYGrid", "kdeYDensity", false,
                scatterX, scatterY, scatterW, scatterH, marginalSize, yMinP, yMaxP, yRangeP, pad, jointColor);
        } else {
        // Draw marginal on bottom (histogram - bars grow UPWARD from baseline)
        // LOOP8：小样本 bins 过少会变成整块色块——最少 4 档且限制柱高
        int bins = Math.min(16, Math.max(4, xData.length / 2));
        double binW = scatterW / bins;
        double[] xCounts = new double[bins];
        for (double v : xData) {
            double binIdx = Math.floor((v - xMinP) / xRangeP * bins);
            int bin = Math.max(0, Math.min(bins - 1, (int) binIdx));
            xCounts[bin]++;
        }
        double xMaxCount = 0;
        for (double c : xCounts) xMaxCount = Math.max(xMaxCount, c);

        double margBarH = marginalSize - 10;
        double histBaselineY = scatterY + scatterH + 5;
        for (int b = 0; b < bins; b++) {
            double barHeight = (xMaxCount > 0) ? xCounts[b] / xMaxCount * margBarH : 0;
            double bx = scatterX + b * binW;
            double by = histBaselineY;
            svg.rect(bx, by, Math.max(1, binW - 2), barHeight).fill(jointColor).opacity(0.45).done();
        }

        // Draw marginal on right (histogram - bars grow RIGHTWARD from baseline)
        int binsY = Math.min(16, Math.max(4, yData.length / 2));
        double binH = scatterH / binsY;
        double[] yCounts = new double[binsY];
        for (double v : yData) {
            double binIdx = Math.floor((v - yMinP) / yRangeP * binsY);
            int bin = Math.max(0, Math.min(binsY - 1, (int) binIdx));
            yCounts[bin]++;
        }
        double yMaxCount = 0;
        for (double c : yCounts) yMaxCount = Math.max(yMaxCount, c);

        double margBarW = marginalSize - 10;
        double histBaselineX = scatterX + scatterW + 5;
        for (int b = 0; b < binsY; b++) {
            double barWidth = (yMaxCount > 0) ? yCounts[b] / yMaxCount * margBarW : 0;
            double bx = histBaselineX;
            double by = scatterY + scatterH - (b + 1) * binH;
            svg.rect(bx, by, barWidth, binH - 1).fill(jointColor).opacity(0.6).done();
        }
        }
    }


    private void drawMarginalKdeFromArrays(SeriesData series, String gridKey, String densityKey, boolean horizontal,
            double scatterX, double scatterY, double scatterW, double scatterH, double marginalSize,
            double axisMinP, double axisMaxP, double axisRangeP, double pad, String color) {
        double[] grid = series.extraData != null ? (double[]) series.extraData.get(gridKey) : null;
        double[] density = series.extraData != null ? (double[]) series.extraData.get(densityKey) : null;
        if (grid == null || density == null || grid.length < 2 || grid.length != density.length) {
            return;
        }
        IVector<Double> dVec = Linalg.vector(density);
        double maxD = dVec.maxValue();
        if (maxD <= 0 || !Double.isFinite(maxD)) {
            maxD = 1;
        }
        StringBuilder path = new StringBuilder();
        if (horizontal) {
            double margBarH = marginalSize - 10;
            double histBaselineY = scatterY + scatterH + 5;
            double plotW = scatterW - 2 * pad;
            path.append(String.format(java.util.Locale.US, "M %.2f %.2f", scatterX + pad, histBaselineY));
            for (int k = 0; k < grid.length; k++) {
                double t = (grid[k] - axisMinP) / axisRangeP;
                if (t < 0 || t > 1) continue;
                double px = scatterX + pad + t * plotW;
                double h = density[k] / maxD * margBarH;
                path.append(String.format(java.util.Locale.US, " L %.2f %.2f", px, histBaselineY + h));
            }
            path.append(String.format(java.util.Locale.US, " L %.2f %.2f Z", scatterX + scatterW - pad, histBaselineY));
        } else {
            double margBarW = marginalSize - 10;
            double histBaselineX = scatterX + scatterW + 5;
            double plotH = scatterH - 2 * pad;
            path.append(String.format(java.util.Locale.US, "M %.2f %.2f", histBaselineX, scatterY + scatterH - pad));
            for (int k = 0; k < grid.length; k++) {
                double t = (axisMaxP - grid[k]) / axisRangeP;
                if (t < 0 || t > 1) continue;
                double py = scatterY + pad + t * plotH;
                double w = density[k] / maxD * margBarW;
                path.append(String.format(java.util.Locale.US, " L %.2f %.2f", histBaselineX + w, py));
            }
            path.append(String.format(java.util.Locale.US, " L %.2f %.2f Z", histBaselineX, scatterY + pad));
        }
        svg.path(path.toString()).fill(color).fillOpacity(0.55).stroke(color).strokeWidth(1.2).done();
    }

    private double min(double[] arr) {
        double m = arr[0];
        for (double v : arr) m = Math.min(m, v);
        return m;
    }

    private double max(double[] arr) {
        double m = arr[0];
        for (double v : arr) m = Math.max(m, v);
        return m;
    }

    private static double[] padRange(double min, double max) {
        if (!Double.isFinite(min) || !Double.isFinite(max)) {
            return new double[] { 0, 1 };
        }
        double margin = (max - min) * 0.1;
        if (margin == 0) {
            margin = Math.abs(min) * 0.1;
        }
        if (margin == 0) {
            margin = 1;
        }
        return new double[] { min - margin, max + margin };
    }
}
