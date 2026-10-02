package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.AxisScaleMapping;
import com.yishape.lab.math.plot.LegendPositions;
import com.yishape.lab.math.plot.svg.RereSvgBuilder;

import java.util.List;
import java.util.Locale;

/**
 * SVG渲染器基类：复用JavaFX渲染器的计算逻辑，输出SVG文本。
 * 每个具体渲染器只需实现 {@link #renderSvgContent(StringBuilder, SeriesData, ChartConfig, ThemeManager)}。
 */
public abstract class AbstractSvgChartRenderer {

    /** 主题色板（长度≥3） */
    protected String[] colorPalette;
    /** 背景色 */
    protected String backgroundColor = "#ffffff";
    /** 文字色 */
    protected String textColor = "#374151";
    /** 坐标轴色 */
    protected String axisColor = "#9ca3af";
    /** 网格色 */
    protected String gridColor = "#e5e7eb";
    /** 标签字体 */
    protected String labelFontFamily = "Arial, sans-serif";
    protected double labelFontSize = 12;
    /** 当前主题管理器（供子类在 renderSvgContent 中使用） */
    protected ThemeManager themeManager;
    /** SVG DSL instance (thread-safe, wraps the render-pass StringBuilder). */
    protected RereSvgBuilder svg;

    // ==================== 公开方法 ====================

    public final String render(SeriesData series, ChartConfig config, String theme) {
        return renderMulti(java.util.List.of(series), config, theme);
    }

    /** 多序列渲染（默认调用单序列render，可被子类覆盖） */
    public String renderMulti(List<SeriesData> seriesList, ChartConfig config, String theme) {
        if (seriesList.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        this.svg = new RereSvgBuilder(sb);
        buildHeader(sb, config);
        themeManager = new ThemeManager(theme);
        applyTheme(themeManager);
        renderBackground(config);
        renderTitle(config);
        for (SeriesData s : seriesList) {
            renderSvgContent(sb, s, config, themeManager);
        }
        renderLegend(seriesList, config, themeManager);
        buildFooter(sb);
        return sb.toString();
    }

    // ==================== 可覆盖方法 ====================

    /** 渲染图表具体内容（柱、线、点等） */
    protected abstract void renderSvgContent(StringBuilder sb, SeriesData series,
                                             ChartConfig config, ThemeManager theme);

    // ==================== 通用SVG构建工具 ====================

    protected void buildHeader(StringBuilder sb, ChartConfig config) {
        sb.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        sb.append("<svg xmlns=\"http://www.w3.org/2000/svg\" ")
          .append("width=\"").append(config.width).append("\" ")
          .append("height=\"").append(config.height).append("\" ")
          .append("viewBox=\"0 0 ").append(config.width).append(" ").append(config.height).append("\">\n");
        sb.append("<defs>\n");
        sb.append("  <style>\n");
        sb.append("    .title { font-family: ").append(fontCss(labelFontFamily))
          .append("; font-size: 15px; font-weight: bold; fill: ").append(textColor).append("; }\n");
        sb.append("    .subtitle { font-family: ").append(fontCss(labelFontFamily))
          .append("; font-size: 11px; fill: ").append(textColor).append("; opacity: 0.7; }\n");
        sb.append("    .axis-label { font-family: ").append(fontCss(labelFontFamily))
          .append("; font-size: 11px; fill: ").append(textColor).append("; }\n");
        sb.append("    .tick-label { font-family: ").append(fontCss(labelFontFamily))
          .append("; font-size: 10px; fill: ").append(textColor).append("; }\n");
        sb.append("  </style>\n");
        sb.append("</defs>\n");
    }

    protected void buildFooter(StringBuilder sb) {
        sb.append("</svg>\n");
    }

    protected void renderBackground(ChartConfig config) {
        svg.rect(0, 0, config.width, config.height).fill(backgroundColor).done();
    }

    protected void renderTitle(ChartConfig config) {
        double cx = config.width / 2.0;
        if (config.title != null && !config.title.isEmpty()) {
            svg.text(cx, 30, config.title).textAnchor("middle").cssClass("title").done();
        }
        if (config.subtitle != null && !config.subtitle.isEmpty()) {
            svg.text(cx, 48, config.subtitle).textAnchor("middle").cssClass("subtitle").done();
        }
    }

    /** PlotStyle 构造器占位色；多序列时应用主题色板索引色（与 Cartesian 绘制一致）。 */
    private static final String PLOT_STYLE_FACTORY_COLOR = "#5470c6";

    protected String resolveSeriesColor(SeriesData s, int index) {
        String paletteColor = colorPalette[index % colorPalette.length];
        if (s.style == null) {
            return paletteColor;
        }
        String c = s.style.getColor();
        if (c == null || c.isEmpty() || PLOT_STYLE_FACTORY_COLOR.equalsIgnoreCase(c)) {
            return paletteColor;
        }
        return c;
    }

    private static String legendLineDash(String lineStyle) {
        if (lineStyle == null || lineStyle.isEmpty()) {
            return null;
        }
        return switch (lineStyle.toLowerCase()) {
            case "dashed", "--" -> "5,5";
            case "dotted", ":" -> "2,3";
            case "dashdot", "-." -> "5,3,2,3";
            default -> null;
        };
    }

    private void drawLegendSwatch(SeriesData s, String color, double lx, double yRow) {
        String t = s.type != null ? s.type : "line";
        double cy = yRow + 12;
        switch (t) {
            case "scatter", "bubble" -> {
                double r = s.style != null && s.style.getMarkerSize() > 0
                    ? Math.max(2.5, s.style.getMarkerSize() * 0.55) : 4;
                svg.circle(lx + 7.5, cy, r / 2).fill(color).stroke(color).strokeWidth(1).done();
            }
            case "area" -> svg.rect(lx, yRow + 5, 15, 11).fill(color).opacity(0.45)
                .stroke(color).strokeWidth(0.85).rx(3).done();
            case "ci_band" -> svg.rect(lx, yRow + 5, 15, 11).fill(color).opacity(0.35)
                .stroke(color).strokeWidth(0.85).rx(3).done();
            case "errorbar" -> {
                svg.line(lx + 7.5, yRow + 4, lx + 7.5, yRow + 18).stroke(color).strokeWidth(1.5).done();
                svg.line(lx + 3, cy, lx + 12, cy).stroke(color).strokeWidth(1.5).done();
            }
            default -> {
                double lw = s.style != null && s.style.getLineWidth() > 0
                    ? Math.min(s.style.getLineWidth(), 2.6) : 1.75;
                String dash = s.style != null ? legendLineDash(s.style.getLineStyle()) : null;
                RereSvgBuilder.LineBuilder lb = svg.line(lx + 1.5, cy, lx + 13.5, cy)
                    .stroke(color).strokeWidth(lw).strokeLinecap("round");
                if (dash != null) {
                    lb.strokeDasharray(dash);
                }
                lb.done();
            }
        }
    }

    /**
     * Render legend as inline SVG elements. Position is controlled by {@code config.legendPosition}.
     */
    protected void renderLegend(List<SeriesData> seriesList,
                                ChartConfig config, ThemeManager theme) {
        if (!config.showLegend || seriesList.size() <= 1) return;
        // Per-slice legends are handled inline by pie/themeRiver renderers
        String type = seriesList.get(0).type;
        if ("pie".equals(type) || "themeRiver".equals(type)) return;
        int n = seriesList.size();
        double itemH = 20;
        // LOOP9：短名（g1/g2）曾被 min 100 撑大图例框，叠住柱体
        double legendNameW = 36;
        for (SeriesData s : seriesList) {
            if (s.name != null) {
                legendNameW = Math.max(legendNameW, Math.min(240, s.name.length() * 7.0 + 4));
            }
        }
        double lw = legendNameW + 26;  // swatch + gap + text
        double lh = n * itemH + 12;
        double boxW = lw + 12;
        double boxH = lh + 10;

        // Resolve position
        String pos = config.legendPosition != null ? config.legendPosition : LegendPositions.TOP_RIGHT;
        if (LegendPositions.BEST.equals(pos)) {
            pos = LegendPositions.TOP_RIGHT;
        }
        double lx, ly;
        double cx = config.width / 2.0;
        double cy = config.height / 2.0;
        switch (pos) {
            case LegendPositions.TOP_LEFT -> {
                lx = config.paddingLeft + 10; ly = config.paddingTop + 30;
            }
            case LegendPositions.BOTTOM_RIGHT -> {
                lx = config.width - config.paddingRight - lw + 20; ly = config.height - config.paddingBottom - lh - 10;
            }
            case LegendPositions.BOTTOM_LEFT -> {
                lx = config.paddingLeft + 10; ly = config.height - config.paddingBottom - lh - 10;
            }
            case LegendPositions.RIGHT -> {
                lx = config.width - config.paddingRight + 5; ly = cy - lh / 2;
            }
            case LegendPositions.LEFT -> {
                lx = config.paddingLeft - lw - 15; ly = cy - lh / 2;
            }
            case LegendPositions.TOP -> {
                lx = cx - lw / 2; ly = config.paddingTop - lh - 10;
            }
            case LegendPositions.BOTTOM -> {
                lx = cx - lw / 2; ly = config.height - config.paddingBottom + 10;
            }
            default -> { // TOP_RIGHT
                lx = config.width - config.paddingRight - lw + 20; ly = config.paddingTop + 30;
            }
        }
        // Clamp to canvas
        lx = Math.max(2, Math.min(lx, Math.max(3, config.width - boxW - 2)));
        ly = Math.max(2, Math.min(ly, Math.max(3, config.height - boxH - 2)));

        String bg = backgroundColor;
        svg.g().cssClass("legend").open();
        svg.rect(lx - 8, ly - 8, boxW, boxH).fill(bg).fillOpacity(0.94).rx(6)
           .stroke(axisColor).strokeWidth(0.9).done();

        for (int i = 0; i < n; i++) {
            SeriesData s = seriesList.get(i);
            String color = resolveSeriesColor(s, i);
            double yRow = ly + i * itemH;
            drawLegendSwatch(s, color, lx, yRow);
            String name = s.name != null ? s.name : "Series " + (i + 1);
            svg.text(lx + 22, yRow + 14, name)
               .cssClass("tick-label").fontSize(11).done();
        }
        svg.gEnd();
    }

    /**
     * Draw only left + bottom axis lines (no top/right), with tick labels.
     */
    protected void drawBoxOnly(ChartConfig config,
                              double xMin, double xMax,
                              double yMin, double yMax,
                              String xLabel, String yLabel) {
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cWidth = cRight - cLeft;
        double cHeight = cBottom - cTop;

        // nice ticks，与数据映射同一 scale（曾：tick 线性插值 + 数据 log 映射 → 标签错位）
        double[] xTickVals = AxisScaleMapping.ticks(xMin, xMax,
                Math.min(axisTickCount(config.width), 10), config.xAxisScale);
        double[] yTickVals = AxisScaleMapping.ticks(yMin, yMax,
                Math.min(axisTickCount(config.height), 8), config.yAxisScale);

        // Grid lines
        if (config.showGrid) {
            svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
            for (double val : yTickVals) {
                double y = AxisScaleMapping.toScreenY(config, val, yMin, yMax, config.yAxisScale);
                svg.line(cLeft, y, cRight, y).done();
            }
            for (double val : xTickVals) {
                double x = AxisScaleMapping.toScreenX(config, val, xMin, xMax, config.xAxisScale);
                svg.line(x, cTop, x, cBottom).done();
            }
            svg.gEnd();
        }

        // X axis (bottom only)
        svg.line(cLeft, cBottom, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        // Y axis (left only)
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();

        // X axis tick labels
        for (double val : xTickVals) {
            double x = AxisScaleMapping.toScreenX(config, val, xMin, xMax, config.xAxisScale);
            svg.text(x, cBottom + 16, formatTickLabel(val, config))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(x, cBottom, x, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Y axis tick labels
        for (double val : yTickVals) {
            double y = AxisScaleMapping.toScreenY(config, val, yMin, yMax, config.yAxisScale);
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Axis labels
        if (xLabel != null && !xLabel.isEmpty()) {
            svg.text(cLeft + cWidth / 2, config.height - 8, xLabel)
               .textAnchor("middle").cssClass("axis-label").done();
        }
        if (yLabel != null && !yLabel.isEmpty()) {
            double cy = cTop + cHeight / 2;
            svg.text(14, cy, yLabel)
               .textAnchor("middle").cssClass("axis-label")
               .transform("rotate(-90, 14, " + (int) cy + ")").done();
        }
    }

    /**
     * 仅 Y 轴数值刻度 + 底/左轴线 + 水平网格（与 JavaFX 箱线/小提琴 {@code drawYAxisOnly} 一致），不画 X 轴刻度数字。
     * 轴标题请再调用 {@link #appendAxisTitleLabels}，避免与假 X 区间 0..1 的刻度混用。
     */
    protected void drawYAxisCartesianFrame(ChartConfig config, double yMin, double yMax) {
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        // nice ticks + 尊重 yscale（曾固定线性 5 等分，log 设置被静默丢弃）
        double[] yTickVals = AxisScaleMapping.ticks(yMin, yMax, 5, config.yAxisScale);

        if (config.showGrid) {
            svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
            for (double val : yTickVals) {
                double y = AxisScaleMapping.toScreenY(config, val, yMin, yMax, config.yAxisScale);
                svg.line(cLeft, y, cRight, y).done();
            }
            svg.gEnd();
        }

        svg.line(cLeft, cBottom, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();

        for (double value : yTickVals) {
            double y = AxisScaleMapping.toScreenY(config, value, yMin, yMax, config.yAxisScale);
            svg.text(cLeft - 6, y + 4, formatTickLabel(value))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }
    }

    /**
     * X/Y 轴标题（与 {@link #drawAxes} 末尾及 JavaFX {@code drawCartesianAxisTitles} 对齐），画在内容之后以便不被遮挡。
     */
    protected void appendAxisTitleLabels(ChartConfig config) {
        String xn = config.xlabel;
        String yn = config.ylabel;
        if ((xn == null || xn.isEmpty()) && (yn == null || yn.isEmpty())) {
            return;
        }
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cWidth = cRight - cLeft;
        double cHeight = cBottom - cTop;
        if (xn != null && !xn.isEmpty()) {
            svg.text(cLeft + cWidth / 2, config.height - 8, xn)
               .textAnchor("middle").cssClass("axis-label").done();
        }
        if (yn != null && !yn.isEmpty()) {
            double cy = cTop + cHeight / 2;
            svg.text(14, cy, yn)
               .textAnchor("middle").cssClass("axis-label")
               .transform("rotate(-90, 14, " + (int) cy + ")").done();
        }
    }

    /**
     * Draw inner box-only axes for a sub-cell region (left+bottom only, no top/right).
     * @param sb SVG string builder
     * @param cellLeft left edge of the cell
     * @param cellTop top edge of the cell
     * @param cellRight right edge of the cell
     * @param cellBottom bottom edge of the cell
     * @param xMin data min for x
     * @param xMax data max for x
     * @param yMin data min for y
     * @param yMax data max for y
     * @param numXTicks number of x ticks
     * @param numYTicks number of y ticks
     */
    protected void drawInnerBox(
                                 double cellLeft, double cellTop, double cellRight, double cellBottom,
                                 double xMin, double xMax, double yMin, double yMax,
                                 int numXTicks, int numYTicks) {
        drawInnerBox(cellLeft, cellTop, cellRight, cellBottom, xMin, xMax, yMin, yMax,
            numXTicks, numYTicks, false);
    }

    /**
     * @param xTickLabelsInside 为 true 时 X 轴数字画在轴线之上（散点区内），避免轴线紧挨下方直方图时与柱条重叠。
     */
    protected void drawInnerBox(
                                 double cellLeft, double cellTop, double cellRight, double cellBottom,
                                 double xMin, double xMax, double yMin, double yMax,
                                 int numXTicks, int numYTicks, boolean xTickLabelsInside) {
        double pad = 8;
        double cellW = cellRight - cellLeft;
        double cellH = cellBottom - cellTop;

        // Axes
        svg.line(cellLeft, cellBottom, cellRight, cellBottom).stroke(axisColor).strokeWidth(0.5).done();
        svg.line(cellLeft, cellTop, cellLeft, cellBottom).stroke(axisColor).strokeWidth(0.5).done();

        // X tick labels
        for (int t = 0; t <= numXTicks; t++) {
            double tfrac = (double) t / numXTicks;
            double tx = cellLeft + pad + tfrac * (cellW - 2 * pad);
            double tickVal = xMin + tfrac * (xMax - xMin);
            double tickY2 = xTickLabelsInside ? cellBottom - 3 : cellBottom + 3;
            svg.line(tx, cellBottom, tx, tickY2).stroke(axisColor).strokeWidth(0.7).done();
            double textY = xTickLabelsInside ? cellBottom - 5 : cellBottom + 10;
            RereSvgBuilder.TextBuilder tb = svg.text(tx, textY, formatTickLabel(tickVal))
                .textAnchor("middle").cssClass("tick-label").fontSize(8);
            if (xTickLabelsInside) {
                tb.dominantBaseline("ideographic");
            }
            tb.done();
        }
        // LOOP8：jointplot/facet 子图补简易 X/Y 刻度数字（曾只有空框）

        // Y tick labels（LOOP8：曾 tickVal=yMax-tfrac*range，导致 Y 轴数值倒置）
        for (int t = 0; t <= numYTicks; t++) {
            double tfrac = (double) t / numYTicks;
            double ty = cellBottom - pad - tfrac * (cellH - 2 * pad);
            double tickVal = yMin + tfrac * (yMax - yMin);
            svg.text(cellLeft - 3, ty, formatTickLabel(tickVal))
               .textAnchor("end").cssClass("tick-label").fontSize(8).dy(".3em").done();
        }
    }

    /**
     * Pairplot 风格：X 刻度写在单元格最底行（labelBaselineY），轴线在 axisY，避免与下方子图重叠。
     */
    protected void drawInsetBottomXTicksInCell(double plotLeft, double plotRight, double axisY,
                                               double labelBaselineY, double xMin, double xMax, int numTicks) {
        if (numTicks < 1) {
            numTicks = 1;
        }
        double pad = 3;
        double span = Math.max(1e-9, plotRight - plotLeft - 2 * pad);
        for (int t = 0; t <= numTicks; t++) {
            double frac = t / (double) numTicks;
            double tx = plotLeft + pad + frac * span;
            double val = xMin + frac * (xMax - xMin);
            svg.line(tx, axisY, tx, axisY - 3).stroke(axisColor).strokeWidth(0.6).done();
            svg.text(tx, labelBaselineY, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label")
               .fontSize(7).dominantBaseline("ideographic").done();
        }
    }

    /** 仅左侧 Y 数值刻度（pairplot 左列等） */
    protected void drawLeftYTicksOnly(double cellLeft, double cellTop, double cellBottom,
                                      double yMin, double yMax, int numTicks) {
        if (numTicks < 1) {
            numTicks = 1;
        }
        double pad = 6;
        double ih = Math.max(1e-9, cellBottom - cellTop - 2 * pad);
        for (int t = 0; t <= numTicks; t++) {
            double frac = t / (double) numTicks;
            double ty = cellBottom - pad - frac * ih;
            double val = yMax - frac * (yMax - yMin);
            svg.line(cellLeft, ty, cellLeft - 3, ty).stroke(axisColor).strokeWidth(0.7).done();
            svg.text(cellLeft - 5, ty + 3, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").fontSize(7).dy(".3em").done();
        }
    }

    /**
     * 绘制笛卡尔坐标轴（带网格、刻度标签、轴标签）。
     * 等同于JavaFX版的drawAxesCartesian。
     */
    protected void drawAxes(ChartConfig config,
                            double xMin, double xMax,
                            double yMin, double yMax,
                            String xLabel, String yLabel) {
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cWidth = cRight - cLeft;
        double cHeight = cBottom - cTop;

        // Grid lines
        int xTicks = Math.min(axisTickCount(config.width), 10);
        int yTicks = Math.min(axisTickCount(config.height), 8);
        if (config.showGrid) {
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
        }

        // Axes
        svg.line(cLeft, cBottom, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cTop, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();

        // X axis tick labels
        for (int i = 0; i <= xTicks; i++) {
            double x = cLeft + i * cWidth / xTicks;
            double val = xMin + i * (xMax - xMin) / xTicks;
            svg.text(x, cBottom + 16, formatTickLabel(val, config))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(x, cBottom, x, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Y axis tick labels
        for (int i = 0; i <= yTicks; i++) {
            double y = cBottom - i * cHeight / yTicks;
            double val = yMin + i * (yMax - yMin) / yTicks;
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }

        // Axis labels
        if (xLabel != null && !xLabel.isEmpty()) {
            svg.text(cLeft + cWidth / 2, config.height - 8, xLabel)
               .textAnchor("middle").cssClass("axis-label").done();
        }
        if (yLabel != null && !yLabel.isEmpty()) {
            double cy = cTop + cHeight / 2;
            svg.text(14, cy, yLabel)
               .textAnchor("middle").cssClass("axis-label")
               .transform("rotate(-90, 14, " + (int) cy + ")").done();
        }
    }

    // ==================== 数据映射工具 ====================

    protected double dataToX(ChartConfig config, double xVal, double xMin, double xMax) {
        return AxisScaleMapping.toScreenX(config, xVal, xMin, xMax, config.xAxisScale);
    }

    protected double dataToY(ChartConfig config, double yVal, double yMin, double yMax) {
        return dataToY(config, yVal, yMin, yMax, config.yAxisScale);
    }

    protected double dataToY(ChartConfig config, double yVal, double yMin, double yMax, PlotAxisScale scale) {
        return AxisScaleMapping.toScreenY(config, yVal, yMin, yMax, scale);
    }

    // ==================== 分位数计算（seaborn标准，Type 7线性插值） ====================

    protected double quantileLinear(double[] sorted, double p) {
        if (sorted == null || sorted.length == 0) return Double.NaN;
        if (sorted.length == 1) return sorted[0];
        double N = sorted.length;
        double pos = (N - 1) * p;
        int i = (int) Math.floor(pos);
        int j = (int) Math.ceil(pos);
        if (i == j) return sorted[i];
        double weight = pos - i;
        return sorted[i] * (1 - weight) + sorted[j] * weight;
    }

    // ==================== 刻度数量 & 格式化 ====================

    protected int axisTickCount(int pixelLength) {
        if (pixelLength <= 200) return 4;
        if (pixelLength <= 400) return 6;
        return 8;
    }

    protected String formatTickLabel(double v) {
        if (Math.abs(v) >= 1e4 || (Math.abs(v) < 0.01 && v != 0)) {
            return String.format(Locale.US, "%.1e", v);
        }
        String s = String.format(Locale.US, "%.2f", v);
        return s.replaceAll("0+$", "").replaceAll("\\.$", "");
    }

    /** Overload that formats as date-time when config.xAxisScale == TIME. */
    protected String formatTickLabel(double v, ChartConfig config) {
        if (config != null && config.xAxisScale == PlotAxisScale.TIME) {
            return com.yishape.lab.math.plot.svg.TimeAxisMapping.format(v);
        }
        return formatTickLabel(v);
    }

    // ==================== 主题 ====================

    public void applyTheme(ThemeManager tm) {
        var cfg = tm.getCurrentConfig();
        colorPalette = tm.getColorPalette();
        backgroundColor = str(cfg.get("backgroundColor"), "#ffffff");
        textColor = str(cfg.get("textColor"), "#374151");
        axisColor = str(cfg.get("axisColor"), "#9ca3af");
        gridColor = str(cfg.get("gridColor"), "#e5e7eb");
        labelFontFamily = str(cfg.get("labelFontFamily"), "Arial, sans-serif");
        labelFontSize = 12;
    }

    private String str(Object v, String def) {
        return v == null ? def : v.toString();
    }

    protected String fontCss(String family) {
        if (family == null || family.isEmpty()) {
            return "sans-serif";
        }
        // CSS 字符串消毒：剔除可闭合 <style> 或注入声明的字符（主题/用户可控字体名）
        String safe = family.replace("\\", "").replace("\"", "")
                .replace("'", "").replace("<", "").replace(">", "")
                .replace(";", "").replace("}", "").replace("{", "")
                .replace("\n", "").replace("\r", "").trim();
        if (safe.isEmpty()) {
            return "sans-serif";
        }
        return safe.contains(",") ? safe : "\"" + safe + "\"";
    }

    // ==================== 共享的图表计算（供子类调用） ====================

    /** 计算箱线图须范围 */
    protected double[] computeWhiskerRange(double[] sorted, double q1, double median, double q3) {
        double dataMin = sorted[0];
        double dataMax = sorted[sorted.length - 1];
        double iqr = q3 - q1;
        double whiskerLo = Math.max(dataMin, q1 - 1.5 * iqr);
        double whiskerHi = Math.min(dataMax, q3 + 1.5 * iqr);
        return new double[]{whiskerLo, whiskerHi, dataMin, dataMax};
    }

    protected double[] computeDataRange(double[] values) {
        double min = Double.MAX_VALUE, max = -Double.MAX_VALUE;
        for (double v : values) {
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return new double[]{min, max};
    }
}
