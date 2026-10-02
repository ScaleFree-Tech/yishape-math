package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.*;

/**
 * Regression plot SVG renderer - scatter with regression line and optional confidence band.
 */
public class SvgRegplotRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        @SuppressWarnings("unchecked")
        double[] xVals = series.extraData != null
            ? (double[]) series.extraData.get("xData") : null;
        @SuppressWarnings("unchecked")
        double[] yVals = series.extraData != null
            ? (double[]) series.extraData.get("yData") : null;
        @SuppressWarnings("unchecked")
        double[] yErrLow = series.extraData != null
            ? (double[]) series.extraData.get("yErrLow") : null;
        @SuppressWarnings("unchecked")
        double[] yErrHigh = series.extraData != null
            ? (double[]) series.extraData.get("yErrHigh") : null;

        if (xVals == null || yVals == null) {
            svg.text(50, 50, "Regplot requires x and y data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cWidth = cRight - cLeft;
        double cHeight = cBottom - cTop;

        double xMin = min(xVals), xMax = max(xVals);
        double yMin = min(yVals), yMax = max(yVals);
        if (yErrLow != null) yMin = Math.min(yMin, min(yErrLow));
        if (yErrHigh != null) yMax = Math.max(yMax, max(yErrHigh));

        double xRange = xMax - xMin;
        double yRange = yMax - yMin;
        if (xRange == 0) xRange = 1;
        if (yRange == 0) yRange = 1;

        // Grid
        int xTicks = Math.min(axisTickCount(config.width), 8);
        int yTicks = Math.min(axisTickCount(config.height), 8);
        svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
        for (int i = 0; i <= yTicks; i++) {
            double yy = cTop + i * cHeight / yTicks;
            svg.line(cLeft, yy, cRight, yy).done();
        }
        for (int i = 0; i <= xTicks; i++) {
            double xx = cLeft + i * cWidth / xTicks;
            svg.line(xx, cTop, xx, cBottom).done();
        }
        svg.gEnd();

        // Axes
        svg.line(cLeft, cBottom, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();

        // X ticks
        for (int i = 0; i <= xTicks; i++) {
            double xx = cLeft + i * cWidth / xTicks;
            double val = xMin + i * xRange / xTicks;
            svg.text(xx, cBottom + 16, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(xx, cBottom, xx, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Y ticks
        for (int i = 0; i <= yTicks; i++) {
            double yy = cBottom - i * cHeight / yTicks;
            double val = yMin + i * yRange / yTicks;
            svg.text(cLeft - 6, yy + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, yy, cLeft - 4, yy).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Confidence band
        if (yErrLow != null && yErrHigh != null) {
            int bandPoints = yErrLow.length;
            StringBuilder bandPath = new StringBuilder();
            for (int i = 0; i < bandPoints; i++) {
                double px = cLeft + (i / (bandPoints - 1.0)) * cWidth;
                double pyHigh = cBottom - (yErrHigh[i] - yMin) / yRange * cHeight;
                if (i == 0) bandPath.append("M").append((int)px).append(",").append((int)pyHigh);
                else bandPath.append("L").append((int)px).append(",").append((int)pyHigh);
            }
            for (int i = bandPoints - 1; i >= 0; i--) {
                double px = cLeft + (i / (bandPoints - 1.0)) * cWidth;
                double pyLow = cBottom - (yErrLow[i] - yMin) / yRange * cHeight;
                bandPath.append("L").append((int)px).append(",").append((int)pyLow);
            }
            bandPath.append("Z");
            svg.path(bandPath.toString()).fill(resolveSeriesColor(series, 0)).opacity(0.35).done();
        }

        // Regression line
        @SuppressWarnings("unchecked")
        double[] xLine = (double[]) (series.extraData != null ? series.extraData.get("xLine") : null);
        @SuppressWarnings("unchecked")
        double[] yLine = (double[]) (series.extraData != null ? series.extraData.get("yLine") : null);
        if (xLine != null && yLine != null && xLine.length > 1) {
            StringBuilder path = new StringBuilder();
            for (int i = 0; i < xLine.length; i++) {
                double px = cLeft + (xLine[i] - xMin) / xRange * cWidth;
                double py = cBottom - (yLine[i] - yMin) / yRange * cHeight;
                if (i == 0) path.append("M").append((int)px).append(",").append((int)py);
                else path.append("L").append((int)px).append(",").append((int)py);
            }
            svg.path(path.toString()).fill("none").stroke(resolveSeriesColor(series, 0)).strokeWidth(2).done();
        }

        // Scatter points
        for (int i = 0; i < xVals.length; i++) {
            double px = cLeft + (xVals[i] - xMin) / xRange * cWidth;
            double py = cBottom - (yVals[i] - yMin) / yRange * cHeight;
            svg.circle(px, py, 4).fill(resolveSeriesColor(series, 0)).opacity(0.6).done();
        }
        appendAxisTitleLabels(config);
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
}
