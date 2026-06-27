package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.List;

/**
 * 小提琴图SVG渲染器（seaborn风格：KDE曲线+内部箱线图）。
 */
public class SvgViolinRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        if (series.y == null) return;
        IVector<Double> yData = series.y;
        if (series.labels != null && series.labels.size() == yData.length()) {
            java.util.LinkedHashMap<String, java.util.List<Double>> groups = new java.util.LinkedHashMap<>();
            for (int i = 0; i < yData.length(); i++) {
                String lab = series.labels.get(i);
                groups.computeIfAbsent(lab != null ? lab : ("G" + i), k -> new java.util.ArrayList<>())
                    .add(yData.get(i));
            }
            if (groups.size() > 1) {
                renderGroupedViolins(groups, config);
                return;
            }
        }

        double[] sorted = new double[yData.length()];
        for (int i = 0; i < yData.length(); i++) sorted[i] = yData.get(i);
        java.util.Arrays.sort(sorted);

        double min = sorted[0], max = sorted[sorted.length - 1];
        double std = calculateStd(sorted);
        double q1 = quantileLinear(sorted, 0.25), q3 = quantileLinear(sorted, 0.75);
        double iqr = q3 - q1;
        double bandwidth = 1.06 * Math.min(std, iqr / 1.34) * Math.pow(series.y.length(), -0.2);
        if (bandwidth <= 0 || Double.isNaN(bandwidth)) bandwidth = (max - min) / 30;
        double kdeMin = min - 3 * bandwidth, kdeMax = max + 3 * bandwidth;

        double chartWidth = config.width - config.paddingLeft - config.paddingRight;
        double centerX = config.paddingLeft + chartWidth / 2;
        double maxViolinWidth = Math.min(50, chartWidth / 8);
        double chartHeight = config.height - config.paddingTop - config.paddingBottom;

        // Y轴
        drawYAxisCartesianFrame(config, kdeMin, kdeMax);

        renderViolinShape(sorted, centerX, maxViolinWidth, colorPalette[0], config, kdeMin, kdeMax);
        appendAxisTitleLabels(config);
    }


    private void renderGroupedViolins(java.util.LinkedHashMap<String, java.util.List<Double>> groups,
                                      ChartConfig config) {
        java.util.List<String> names = new java.util.ArrayList<>(groups.keySet());
        int g = names.size();
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double chartWidth = cRight - cLeft;
        double slot = chartWidth / g;
        double globalMin = Double.MAX_VALUE;
        double globalMax = -Double.MAX_VALUE;
        java.util.List<double[]> groupSorted = new java.util.ArrayList<>();
        for (String name : names) {
            java.util.List<Double> vals = groups.get(name);
            double[] sorted = new double[vals.size()];
            for (int i = 0; i < vals.size(); i++) sorted[i] = vals.get(i);
            java.util.Arrays.sort(sorted);
            groupSorted.add(sorted);
            globalMin = Math.min(globalMin, sorted[0]);
            globalMax = Math.max(globalMax, sorted[sorted.length - 1]);
        }
        double pad = (globalMax - globalMin) * 0.15;
        if (pad <= 0) pad = 1;
        double displayMin = globalMin - pad;
        double displayMax = globalMax + pad;
        drawYAxisCartesianFrame(config, displayMin, displayMax);
        double maxViolinWidth = Math.min(50, slot * 0.55);
        for (int gi = 0; gi < g; gi++) {
            double centerX = cLeft + slot * gi + slot / 2.0;
            renderViolinShape(groupSorted.get(gi), centerX, maxViolinWidth,
                colorPalette[gi % colorPalette.length], config, displayMin, displayMax);
            svg.text(centerX, config.height - config.paddingBottom + 34, names.get(gi))
               .textAnchor("middle").cssClass("tick-label").done();
        }
        appendAxisTitleLabels(config);
    }

    private void renderViolinShape(double[] sorted, double centerX, double maxViolinWidth,
                                   String strokeColor, ChartConfig config,
                                   double yMin, double yMax) {
        double min = sorted[0], max = sorted[sorted.length - 1];
        double q1 = quantileLinear(sorted, 0.25), median = quantileLinear(sorted, 0.50);
        double q3 = quantileLinear(sorted, 0.75), iqr = q3 - q1;

        double std = calculateStd(sorted);
        double bandwidth = 1.06 * Math.min(std, iqr / 1.34) * Math.pow(sorted.length, -0.2);
        if (bandwidth <= 0 || Double.isNaN(bandwidth)) bandwidth = (max - min) / 30;

        int numPoints = 200;

        double[] kdeValues = new double[numPoints], py = new double[numPoints];
        double maxKde = 0;
        double normFactor = 1.0 / (Math.sqrt(2 * Math.PI) * sorted.length * bandwidth);
        for (int i = 0; i < numPoints; i++) {
            double y = yMin + (yMax - yMin) * i / (numPoints - 1);
            double kde = 0;
            for (double v : sorted) {
                double u = (y - v) / bandwidth;
                kde += Math.exp(-0.5 * u * u);
            }
            kde *= normFactor;
            kdeValues[i] = kde;
            maxKde = Math.max(maxKde, kde);
            py[i] = dataToY(config, y, yMin, yMax);
        }

        // Violin fill

        StringBuilder pathD = new StringBuilder();
        pathD.append(String.format("M %.1f %.1f", centerX, py[0]));
        for (int i = 1; i < numPoints; i++) {
            double w = (kdeValues[i] / maxKde) * maxViolinWidth;
            pathD.append(String.format(" L %.1f %.1f", centerX + w, py[i]));
        }
        pathD.append(String.format(" L %.1f %.1f", centerX, py[numPoints - 1]));
        for (int i = numPoints - 2; i >= 0; i--) {
            double w = (kdeValues[i] / maxKde) * maxViolinWidth;
            pathD.append(String.format(" L %.1f %.1f", centerX - w, py[i]));
        }
        pathD.append(" Z");
        svg.path(pathD.toString()).fill(strokeColor).fillOpacity(0.6).stroke(strokeColor).strokeWidth(1.5).done();

        // Inner box plot
        double boxW = maxViolinWidth * 0.15;
        double q1Y = dataToY(config, q1, yMin, yMax);
        double medY = dataToY(config, median, yMin, yMax);
        double q3Y = dataToY(config, q3, yMin, yMax);
        double lwrW = Math.max(min, q1 - 1.5 * iqr);
        double uprW = Math.min(max, q3 + 1.5 * iqr);
        double lwrY = dataToY(config, lwrW, yMin, yMax);
        double uprY = dataToY(config, uprW, yMin, yMax);

        svg.rect(centerX - boxW / 2, q3Y, boxW, q1Y - q3Y)
           .fill("white").fillOpacity(0.9).stroke(textColor).strokeWidth(1.2).done();
        svg.line(centerX - boxW / 2 - 2, medY, centerX + boxW / 2 + 2, medY)
           .stroke(textColor).strokeWidth(2).done();

        // Whiskers
        double whiskerW = boxW * 0.6;
        svg.line(centerX, q3Y, centerX, uprY).stroke(textColor).strokeWidth(1).done();
        svg.line(centerX - whiskerW / 2, uprY, centerX + whiskerW / 2, uprY)
           .stroke(textColor).strokeWidth(1).done();
        svg.line(centerX, q1Y, centerX, lwrY).stroke(textColor).strokeWidth(1).done();
        svg.line(centerX - whiskerW / 2, lwrY, centerX + whiskerW / 2, lwrY)
           .stroke(textColor).strokeWidth(1).done();

    }

    private double calculateStd(double[] data) {
        double mean = 0;
        for (double v : data) mean += v;
        mean /= data.length;
        double variance = 0;
        for (double v : data) { double d = v - mean; variance += d * d; }
        variance /= data.length;
        return Math.sqrt(variance);
    }

}
