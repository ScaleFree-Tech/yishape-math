package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.HeatmapRaster;
import com.yishape.lab.util.Messages;

import java.util.List;

/**
 * 热力图SVG渲染器（冷暖色渐变 + 颜色条）。
 */
public class SvgHeatmapRenderer extends AbstractSvgChartRenderer {

    private static final double COLORBAR_MIN_WIDTH = 16;
    private static final double COLORBAR_MAX_WIDTH = 26;
    private static final double CELL_GAP = 1;

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        if (series.extraData == null) {
            svg.text(50, 50, Messages.get("plot.renderer.heatmap.missing_extradata"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        Object matrixObj = series.extraData.get("matrixData");
        if (!(matrixObj instanceof IMatrix)) {
            svg.text(50, 50, Messages.get("plot.renderer.heatmap.missing_matrixdata"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        IMatrix<Double> matrix = (IMatrix<Double>) matrixObj;

        List<String> xLabels = series.extraData.get("xLabels") instanceof List
            ? (List<String>) series.extraData.get("xLabels") : null;
        List<String> yLabels = series.extraData.get("yLabels") instanceof List
            ? (List<String>) series.extraData.get("yLabels") : null;

        int rows = matrix.getRowNum();
        int cols = matrix.getColNum();

        // 色标 min/max 用原始数据
        double minValue = Double.MAX_VALUE;
        double maxValue = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                double v = matrix.get(i, j);
                minValue = Math.min(minValue, v);
                maxValue = Math.max(maxValue, v);
            }
        }

        // 大数据块均值聚合（防每格一 rect 的 DOM 爆炸）
        double[][] cellData;
        int drawRows = rows;
        int drawCols = cols;
        int cap = config.maxHeatmapCells;
        if (cap > 0 && (long) rows * cols > (long) cap * cap) {
            cellData = HeatmapRaster.aggregate(HeatmapRaster.fromMatrix(matrix), cap, cap);
            drawRows = cellData.length;
            drawCols = cellData[0].length;
        } else {
            cellData = HeatmapRaster.fromMatrix(matrix);
        }

        double colorBarWidth = Math.min(COLORBAR_MAX_WIDTH,
            Math.max(COLORBAR_MIN_WIDTH, (config.width - config.paddingLeft - config.paddingRight) / 25.0));
        double chartWidth = config.width - config.paddingLeft - config.paddingRight - colorBarWidth - 10;
        double chartHeight = config.height - config.paddingTop - config.paddingBottom;
        double cellWidth = chartWidth / drawCols;
        double cellHeight = chartHeight / drawRows;

        double valueRange = maxValue - minValue;

        // Heatmap cells
        for (int i = 0; i < drawRows; i++) {
            for (int j = 0; j < drawCols; j++) {
                double value = cellData[i][j];
                double normalized = valueRange > 0 ? (value - minValue) / valueRange : 0.5;
                if (Double.isNaN(normalized)) {
                    normalized = 0.5;
                }
                String cellColor = interpolateColor(normalized);

                double x = config.paddingLeft + j * cellWidth;
                double y = config.paddingTop + i * cellHeight;
                double cw = Math.max(0.4, cellWidth - CELL_GAP);
                double ch = Math.max(0.4, cellHeight - CELL_GAP);
                svg.rect(x, y, cw, ch)
                   .fill(cellColor).done();
            }
        }

        svg.rect(config.paddingLeft, config.paddingTop, chartWidth, chartHeight)
           .fill("none").stroke(axisColor).strokeWidth(1).done();

        if (xLabels != null) {
            for (int j = 0; j < drawCols && j < xLabels.size(); j++) {
                double cx = config.paddingLeft + j * cellWidth + (cellWidth - CELL_GAP) / 2;
                svg.text(cx, config.height - config.paddingBottom + 18, xLabels.get(j))
                   .textAnchor("middle").cssClass("tick-label").done();
            }
        }
        if (yLabels != null) {
            for (int i = 0; i < drawRows && i < yLabels.size(); i++) {
                double cy = config.paddingTop + i * cellHeight + (cellHeight - CELL_GAP) / 2;
                svg.text(config.paddingLeft - 6, cy + 4, yLabels.get(i))
                   .textAnchor("end").cssClass("tick-label").done();
            }
        }

        // Color bar
        double cbX = config.paddingLeft + chartWidth + 10;
        double cbHeight = chartHeight;
        for (int i = 0; i < 50; i++) {
            double t = i / 49.0;
            double norm = 1.0 - t;
            String c = interpolateColor(norm);
            double y = config.paddingTop + t * cbHeight;
            double h = cbHeight / 50;
            svg.rect(cbX, y, colorBarWidth, h + 1).fill(c).done();
        }
        svg.rect(cbX, config.paddingTop, colorBarWidth, cbHeight)
           .fill("none").stroke(axisColor).strokeWidth(1).done();

        // Color bar labels
        svg.text(cbX + colorBarWidth + 4, config.paddingTop + 4, formatTickLabel(maxValue))
           .cssClass("tick-label").done();
        svg.text(cbX + colorBarWidth + 4, config.paddingTop + cbHeight, formatTickLabel(minValue))
           .cssClass("tick-label").done();

        appendAxisTitleLabels(config);
    }

    private String interpolateColor(double t) {
        // 冷色(#4d8f72) -> 暖色(#c45b5b) 插值
        double r1 = 0.302, g1 = 0.561, b1 = 0.447; // #4d8f72 cold
        double r2 = 0.769, g2 = 0.357, b2 = 0.357; // #c45b5b warm
        double r = r1 + (r2 - r1) * t;
        double g = g1 + (g2 - g1) * t;
        double b = b1 + (b2 - b1) * t;
        int ri = (int) Math.round(r * 255);
        int gi = (int) Math.round(g * 255);
        int bi = (int) Math.round(b * 255);
        return String.format("#%02x%02x%02x", ri, gi, bi);
    }
}
