package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;

import java.util.List;

import com.yishape.lab.util.Messages;

/**
 * 子图网格 SVG：普通笛卡尔格子、pairplot（p×p �?JavaFx facet 同构）、jointplot（委�?{@link SvgJointplotRenderer}）�? */
public class SvgSubplotsRenderer extends AbstractSvgChartRenderer {

    private static final int PAIR_LEFT_TICK_BAND = 34;
    private static final int PAIR_BOTTOM_TICK_BAND = 14;
    private static final int PAIR_TOP_PAD = 4;
    private static final int PAIR_RIGHT_PAD = 4;

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        String facetLayout = series.extraData != null
            ? (String) series.extraData.get("facetLayout") : null;
        if ("jointplot".equals(facetLayout)) {
            renderJointplotDelegate(sb, series, config, themeManager);
            return;
        }
        if ("pairplot".equals(facetLayout)) {
            renderPairplotFacetGrid(sb, series, config, themeManager);
            return;
        }
        renderCartesianFacetGrid(series, config, themeManager);
    }

    private void renderJointplotDelegate(StringBuilder sb, SeriesData series, ChartConfig config,
                                        ThemeManager themeManager) {
        SeriesData syn = new SeriesData("_joint", null, null, new PlotStyle(), "jointplot");
        syn.extraData.put("xData", series.extraData.get("xData"));
        syn.extraData.put("yData", series.extraData.get("yData"));
        syn.extraData.put("marginal", series.extraData.getOrDefault("marginal", "hist"));
        for (String kdeKey : new String[] { "kdeXGrid", "kdeXDensity", "kdeYGrid", "kdeYDensity" }) {
            if (series.extraData.containsKey(kdeKey)) {
                syn.extraData.put(kdeKey, series.extraData.get(kdeKey));
            }
        }
        // reg 拟合线/置信带必须转发，否则子图委托渲染时丢失
        for (String regKey : new String[] { "regSlope", "regIntercept",
                "regBandX", "regBandLo", "regBandHi" }) {
            if (series.extraData.containsKey(regKey)) {
                syn.extraData.put(regKey, series.extraData.get(regKey));
            }
        }
        SvgJointplotRenderer jr = new SvgJointplotRenderer();
        jr.svg = this.svg;
        jr.applyTheme(themeManager);
        jr.renderSvgContent(sb, syn, config, themeManager);
    }

    @SuppressWarnings("unchecked")
    private void renderPairplotFacetGrid(StringBuilder sb, SeriesData series, ChartConfig config,
                                         ThemeManager themeManager) {
        List<SeriesData> subplotSeries = series.extraData != null
            ? (List<SeriesData>) series.extraData.get("subplotSeries") : null;
        List<String> columnNames = series.extraData != null
            ? (List<String>) series.extraData.get("columnNames") : null;
        int[] grid = series.extraData != null
            ? (int[]) series.extraData.get("grid") : new int[]{1, 1};

        int rows = grid[0], cols = grid[1];
        if (rows <= 0) rows = 1;
        if (cols <= 0) cols = 1;
        if (subplotSeries == null || subplotSeries.isEmpty()) {
            svg.text(50, 50, Messages.get("plot.renderer.pairplot.no_grid_data"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double marginTop = 72;
        double marginRight = 32;
        double marginBottom = 44;
        double marginLeft = 72;
        double labelArea = 50;
        double cellGap = 8;

        double availW = config.width - marginLeft - marginRight - labelArea;
        double availH = config.height - marginTop - marginBottom - labelArea;
        double cellW = (availW - cellGap * (cols - 1)) / cols;
        double cellH = (availH - cellGap * (rows - 1)) / rows;

        for (int j = 0; j < cols; j++) {
            double x = marginLeft + labelArea + j * cellW + cellW / 2;
            int labelY = (int) (marginTop - 6);
            String name = (columnNames != null && j < columnNames.size()) ? columnNames.get(j) : "Var" + j;
            svg.text(x, labelY, name).textAnchor("middle").cssClass("tick-label")
               .transform(String.format("rotate(-30,%d,%d)", (int)x, labelY)).done();
        }
        for (int i = 0; i < rows; i++) {
            double y = marginTop + labelArea + i * cellH + cellH / 2;
            int labelX = (int) (marginLeft - 6);
            String name = (columnNames != null && i < columnNames.size()) ? columnNames.get(i) : "Var" + i;
            svg.text(labelX, y, name).textAnchor("end").cssClass("tick-label")
               .transform(String.format("rotate(-90,%d,%d)", labelX, (int)y)).done();
        }

        int count = Math.min(subplotSeries.size(), rows * cols);
        for (int idx = 0; idx < count; idx++) {
            int row = idx / cols;
            int col = idx % cols;
            double x = marginLeft + labelArea + col * (cellW + cellGap);
            double y = marginTop + labelArea + row * (cellH + cellGap);
            double innerW = cellW - 4;
            double innerH = cellH - 4;
            SeriesData sub = subplotSeries.get(idx);
            String color = cellColor(sub, idx);
            double[] colMinArr = series.extraData != null
                ? (double[]) series.extraData.get("pairplotColMin") : null;
            double[] colMaxArr = series.extraData != null
                ? (double[]) series.extraData.get("pairplotColMax") : null;
            double colXMin = 0, colXMax = 1, rowYMin = 0, rowYMax = 1;
            if (colMinArr != null && col < colMinArr.length) {
                colXMin = colMinArr[col];
                colXMax = colMaxArr[col];
            }
            if (colMinArr != null && row < colMinArr.length) {
                rowYMin = colMinArr[row];
                rowYMax = colMaxArr[row];
            }
            if (sub == null || "empty".equals(sub.type)) {
                drawEmptyFacetCell(x, y, innerW, innerH, row, col, rows, cols,
                    colXMin, colXMax, rowYMin, rowYMax);
                continue;
            }
            String t = sub.type != null ? sub.type : "scatter";
            if ("histogram".equals(t)) {
                drawMiniHistogramFromY(sb, sub, x, y, innerW, innerH, color,
                    row, col, rows, cols, colXMin, colXMax);
            } else if ("line".equals(t)) {
                drawMiniLine(sb, sub, x, y, innerW, innerH, color,
                    row, col, rows, cols, colXMin, colXMax, rowYMin, rowYMax);
            } else if ("scatter".equals(t)) {
                @SuppressWarnings("unchecked")
                List<String> hueList = series.extraData != null
                        && series.extraData.get("pairplotHue") instanceof List
                        ? (List<String>) series.extraData.get("pairplotHue") : null;
                drawMiniScatter(sb, sub, x, y, innerW, innerH, color,
                    row, col, rows, cols, colXMin, colXMax, rowYMin, rowYMax, hueList);
            } else {
                drawEmptyFacetCell(x, y, innerW, innerH, row, col, rows, cols,
                    colXMin, colXMax, rowYMin, rowYMax);
            }
        }
    }

    private String cellColor(SeriesData sub, int idx) {
        if (sub.style != null && sub.style.getColor() != null && !sub.style.getColor().isEmpty()) {
            return sub.style.getColor();
        }
        return colorPalette[idx % colorPalette.length];
    }

    private void drawPairplotAxisFrame(double plotLeft, double plotRight, double plotTop, double plotBottom,
                                       int row, int col, int rows, int cols,
                                       double xMin, double xMax, double yMin, double yMax,
                                       double cellY, double cellH) {
        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();
        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();
        if (col == 0) {
            drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);
        }
        if (row == rows - 1) {
            drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, cellY + cellH - 2, xMin, xMax, 3);
        }
    }

    private void drawEmptyFacetCell(double x, double y, double w, double h,
                                    int row, int col, int rows, int cols,
                                    double xMin, double xMax, double yMin, double yMax) {
        double plotLeft = x + PAIR_LEFT_TICK_BAND;
        double plotRight = x + w - PAIR_RIGHT_PAD;
        double plotTop = y + PAIR_TOP_PAD;
        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;
        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,
            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);
    }

    private void drawMiniHistogramFromY(StringBuilder sb, SeriesData sub,
                                        double x, double y, double w, double h, String color,
                                        int row, int col, int rows, int cols,
                                        double xMin, double xMax) {
        if (sub.y == null || sub.y.length() == 0) {
            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, 0, 1);
            return;
        }
        double plotLeft = x + PAIR_LEFT_TICK_BAND;
        double plotRight = x + w - PAIR_RIGHT_PAD;
        double plotTop = y + PAIR_TOP_PAD;
        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;
        double pw = Math.max(1, plotRight - plotLeft);
        double ph = Math.max(1, plotBottom - plotTop);

        int n = sub.y.length();
        double[] data = new double[n];
        for (int i = 0; i < n; i++) {
            data[i] = sub.y.get(i);
        }
        java.util.Arrays.sort(data);
        double dataMin = xMin;
        double dataMax = xMax;
        double dataRange = dataMax - dataMin;
        if (dataRange <= 0) {
            dataRange = 1;
        }
        int bins = Math.min(20, Math.max(2, n / 3));
        double binW = pw / bins;
        double[] counts = new double[bins];
        for (double v : data) {
            int bin = (int) ((v - dataMin) / dataRange * bins);
            if (bin >= bins) {
                bin = bins - 1;
            }
            if (bin < 0) {
                bin = 0;
            }
            counts[bin]++;
        }
        double maxCount = 0;
        for (double c : counts) {
            maxCount = Math.max(maxCount, c);
        }
        if (maxCount <= 0) {
            maxCount = 1;
        }
        double barH = ph - 4;
        double padX = 2;
        for (int b = 0; b < bins; b++) {
            double barHeight = (maxCount > 0) ? counts[b] / maxCount * barH : 0;
            double bx = plotLeft + padX + b * binW;
            double by = plotBottom - barHeight;
            svg.rect(bx, by, binW - 1, barHeight).fill(color).opacity(0.6).done();
        }
        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,
            row, col, rows, cols, dataMin, dataMax, 0, maxCount, y, h);
        // LOOP7：HIST 对角 + hue 时必须叠加分组直方图（曾只写 extraData 未绘制）
        drawHueHistogramsOverlay(sub, plotLeft, plotRight, plotTop, plotBottom,
                padX, pw, ph, dataMin, dataMax, 0, maxCount);
    }

    private void drawMiniLine(StringBuilder sb, SeriesData sub,
                              double x, double y, double w, double h, String color,
                              int row, int col, int rows, int cols,
                              double xMin, double xMax, double yMin, double yMax) {
        if (sub.x == null || sub.y == null) {
            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);
            return;
        }
        int n = Math.min(sub.x.length(), sub.y.length());
        if (n < 2) {
            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);
            return;
        }
        double xRange = xMax - xMin;
        double yRange = yMax - yMin;
        if (xRange == 0) {
            xRange = 1;
        }
        if (yRange == 0) {
            yRange = 1;
        }
        double plotLeft = x + PAIR_LEFT_TICK_BAND;
        double plotRight = x + w - PAIR_RIGHT_PAD;
        double plotTop = y + PAIR_TOP_PAD;
        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;
        double pad = 4;
        double iw = Math.max(1e-9, plotRight - plotLeft - 2 * pad);
        double ih = Math.max(1e-9, plotBottom - plotTop - 2 * pad);
        StringBuilder path = new StringBuilder();
        for (int i = 0; i < n; i++) {
            double px = plotLeft + pad + (sub.x.get(i) - xMin) / xRange * iw;
            double py = plotBottom - pad - (sub.y.get(i) - yMin) / yRange * ih;
            path.append(i == 0 ? "M" : "L").append((int) px).append(",").append((int) py);
        }
        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,
            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);
        // seaborn 式对角分组直方图（hueHist*）叠加在主曲线之上
        drawHueHistogramsOverlay(sub, plotLeft, plotRight, plotTop, plotBottom, pad, iw, ih,
                xMin, xMax, yMin, yMax);
        svg.path(path.toString()).fill("none").stroke(color).strokeWidth(1.5).done();
    }

    /** 对角 hue 分组直方图：半透明柱按组叠画，共享 bins。 */
    private void drawHueHistogramsOverlay(SeriesData sub,
                                          double plotLeft, double plotRight,
                                          double plotTop, double plotBottom,
                                          double pad, double iw, double ih,
                                          double xMin, double xMax,
                                          double yMin, double yMax) {
        if (sub.extraData == null || !(sub.extraData.get("hueHistCounts") instanceof java.util.List<?> countsList)
                || !(sub.extraData.get("hueHistColors") instanceof java.util.List<?> colors)
                || !(sub.extraData.get("hueHistBins") instanceof Integer)) {
            return;
        }
        int nBins = (Integer) sub.extraData.get("hueHistBins");
        double hMin = sub.extraData.get("hueHistMin") instanceof Number
                ? ((Number) sub.extraData.get("hueHistMin")).doubleValue() : xMin;
        double hMax = sub.extraData.get("hueHistMax") instanceof Number
                ? ((Number) sub.extraData.get("hueHistMax")).doubleValue() : xMax;
        if (nBins <= 0 || !(hMax > hMin)) {
            return;
        }
        double maxCount = 0;
        for (Object oc : countsList) {
            if (oc instanceof double[] cs) {
                for (double c : cs) maxCount = Math.max(maxCount, c);
            }
        }
        if (maxCount <= 0) {
            maxCount = 1;
        }
        double binW = (hMax - hMin) / nBins;
        double barW = Math.max(1.0, iw / nBins * 0.7);
        for (int g = 0; g < countsList.size(); g++) {
            if (!(countsList.get(g) instanceof double[] cs)) continue;
            String c = g < colors.size() ? String.valueOf(colors.get(g)) : colorPalette[0];
            for (int b = 0; b < nBins && b < cs.length; b++) {
                double xv = hMin + (b + 0.5) * binW;
                double px = plotLeft + pad + (xv - xMin) / Math.max(1e-9, xMax - xMin) * iw;
                double bh = (cs[b] / maxCount) * ih * 0.85;
                svg.rect(px - barW / 2, plotBottom - pad - bh, barW, bh)
                   .fill(c).opacity(0.35).done();
            }
        }
    }

    private void drawMiniScatter(StringBuilder sb, SeriesData sub,
                                 double x, double y, double w, double h, String color,
                                 int row, int col, int rows, int cols,
                                 double xMin, double xMax, double yMin, double yMax,
                                 List<String> hueList) {
        if (sub.x == null || sub.y == null) {
            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);
            return;
        }
        int n = Math.min(sub.x.length(), sub.y.length());
        if (n == 0) {
            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);
            return;
        }
        double xRange = xMax - xMin;
        double yRange = yMax - yMin;
        if (xRange == 0) {
            xRange = 1;
        }
        if (yRange == 0) {
            yRange = 1;
        }
        double plotLeft = x + PAIR_LEFT_TICK_BAND;
        double plotRight = x + w - PAIR_RIGHT_PAD;
        double plotTop = y + PAIR_TOP_PAD;
        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;
        double pad = 4;
        double iw = Math.max(1e-9, plotRight - plotLeft - 2 * pad);
        double ih = Math.max(1e-9, plotBottom - plotTop - 2 * pad);
        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,
            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);
        for (int i = 0; i < n; i++) {
            double px = plotLeft + pad + (sub.x.get(i) - xMin) / xRange * iw;
            double py = plotBottom - pad - (sub.y.get(i) - yMin) / yRange * ih;
            String c = color;
            if (hueList != null && i < hueList.size() && hueList.get(i) != null) {
                c = colorPalette[Math.floorMod(hueList.get(i).hashCode(), colorPalette.length)];
            }
            svg.circle(px, py, 2).fill(c).opacity(0.55).done();
        }
    }

    @SuppressWarnings("unchecked")
    private void renderCartesianFacetGrid(SeriesData series, ChartConfig config,
                                          ThemeManager themeManager) {
        List<SeriesData> subplotSeries = series.extraData != null
            ? (List<SeriesData>) series.extraData.get("subplotSeries") : null;
        int[] grid = series.extraData != null
            ? (int[]) series.extraData.get("grid") : new int[]{1, 1};

        int rows = grid[0], cols = grid[1];
        if (rows <= 0) rows = 1;
        if (cols <= 0) cols = 1;

        if (subplotSeries == null || subplotSeries.isEmpty()) {
            svg.text(50, 50, Messages.get("plot.renderer.subplots.no_grid_data"))
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double marginTop = 30;
        double marginRight = 20;
        double marginBottom = 40;
        double marginLeft = 50;
        double gap = 10;

        double totalW = config.width - marginLeft - marginRight;
        double totalH = config.height - marginTop - marginBottom;
        double cellW = (totalW - gap * (cols - 1)) / cols;
        double cellH = (totalH - gap * (rows - 1)) / rows;

        // facet_grid：sharex/sharey 时先扫全局范围
        double shareXMin = Double.MAX_VALUE, shareXMax = -Double.MAX_VALUE;
        double shareYMin = Double.MAX_VALUE, shareYMax = -Double.MAX_VALUE;
        int count = Math.min(subplotSeries.size(), rows * cols);
        if (config.facetShareX || config.facetShareY) {
            for (int idx = 0; idx < count; idx++) {
                SeriesData sub = subplotSeries.get(idx);
                if (sub == null || sub.x == null || sub.y == null) continue;
                double[] xd = sub.xData();
                double[] yd = sub.yData();
                int n = Math.min(xd.length, yd.length);
                for (int i = 0; i < n; i++) {
                    if (config.facetShareX) {
                        shareXMin = Math.min(shareXMin, xd[i]);
                        shareXMax = Math.max(shareXMax, xd[i]);
                    }
                    if (config.facetShareY) {
                        shareYMin = Math.min(shareYMin, yd[i]);
                        shareYMax = Math.max(shareYMax, yd[i]);
                    }
                }
            }
        }

        for (int idx = 0; idx < count; idx++) {
            SeriesData sub = subplotSeries.get(idx);
            int row = idx / cols;
            int col = idx % cols;
            double x = marginLeft + col * (cellW + gap);
            double y = marginTop + row * (cellH + gap);

            if (sub == null) {
                svg.rect(x, y, cellW, cellH).fill("none").stroke(axisColor)
                   .strokeWidth(0.5).strokeDasharray("3,2").done();
                continue;
            }
            IVector<Double> xs = sub.x;
            IVector<Double> ys = sub.y;
            if (xs == null || ys == null) {
                svg.rect(x, y, cellW, cellH).fill("none").stroke(axisColor)
                   .strokeWidth(0.5).strokeDasharray("3,2").done();
                continue;
            }

            int n = Math.min(xs.length(), ys.length());
            double xMin = Double.MAX_VALUE, xMax = -Double.MAX_VALUE;
            double yMin = Double.MAX_VALUE, yMax = -Double.MAX_VALUE;
            double[] xd = sub.xData();
            double[] yd = sub.yData();
            for (int i = 0; i < n; i++) {
                double xv = xd[i];
                double yv = yd[i];
                xMin = Math.min(xMin, xv);
                xMax = Math.max(xMax, xv);
                yMin = Math.min(yMin, yv);
                yMax = Math.max(yMax, yv);
            }
            if (config.facetShareX && shareXMax > shareXMin) {
                xMin = shareXMin;
                xMax = shareXMax;
            }
            if (config.facetShareY && shareYMax > shareYMin) {
                yMin = shareYMin;
                yMax = shareYMax;
            }
            double xRange = xMax - xMin;
            double yRange = yMax - yMin;
            if (xRange == 0) xRange = 1;
            if (yRange == 0) yRange = 1;

            double pad = 5;
            String type = sub.type != null ? sub.type : "scatter";
            // LOOP2：普通 facet 格子必须尊重 series.style（曾只用色板，styleString 在 subplots 中丢失）
            String color = cellColor(sub, idx);

            // LOOP8：facet 格子补简易刻度数字（曾只有空框，sharex 无法目视验证）
            if (!config.facetShareX || col == cols - 1) {
                for (int tk = 0; tk <= 2; tk++) {
                    double xv = xMin + (xMax - xMin) * tk / 2.0;
                    double px = x + pad + (xv - xMin) / xRange * (cellW - 2 * pad);
                    svg.text(px, y + cellH - 4, formatTickLabel(xv))
                       .textAnchor("middle").cssClass("tick-label").fontSize(8).done();
                }
            }
            if (!config.facetShareY || col == 0) {
                for (int tk = 0; tk <= 2; tk++) {
                    double yv = yMin + (yMax - yMin) * tk / 2.0;
                    double py = y + cellH - pad - (yv - yMin) / yRange * (cellH - 2 * pad);
                    svg.text(x + 4, py + 3, formatTickLabel(yv))
                       .textAnchor("start").cssClass("tick-label").fontSize(8).done();
                }
            }

            if ("line".equals(type) || "area".equals(type)) {
                StringBuilder path = new StringBuilder();
                for (int i = 0; i < n; i++) {
                    double px = x + pad + (xs.get(i) - xMin) / xRange * (cellW - 2 * pad);
                    double py = y + cellH - pad - (ys.get(i) - yMin) / yRange * (cellH - 2 * pad);
                    if (i == 0) path.append("M").append((int) px).append(",").append((int) py);
                    else path.append("L").append((int) px).append(",").append((int) py);
                }
                svg.path(path.toString()).fill("none").stroke(color).strokeWidth(1.5).done();
            } else {
                for (int i = 0; i < n; i++) {
                    double px = x + pad + (xs.get(i) - xMin) / xRange * (cellW - 2 * pad);
                    double py = y + cellH - pad - (ys.get(i) - yMin) / yRange * (cellH - 2 * pad);
                    svg.circle(px, py, 2).fill(color).opacity(0.5).done();
                }
            }

            svg.rect(x, y, cellW, cellH).fill("none").stroke(axisColor).strokeWidth(0.5).done();
        }
    }
}
