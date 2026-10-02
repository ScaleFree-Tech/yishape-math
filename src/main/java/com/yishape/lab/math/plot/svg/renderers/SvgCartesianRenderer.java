package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.AxisScaleMapping;
import com.yishape.lab.math.plot.svg.RereSvgBuilder;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * 笛卡尔图表SVG渲染器：折线、散点、面积图、阶梯图、气泡图、误差棒、置信带。
 * 支持对数坐标轴、双Y轴、副Y轴标签。
 */
public class SvgCartesianRenderer extends AbstractSvgChartRenderer {

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        // 多序列委托给 renderMultiSeries，最终 dispatch 到各子方法
        List<SeriesData> allSeries = new ArrayList<>();
        allSeries.add(series);
        renderMultiSeries(sb, allSeries, config, themeManager);
    }

    @Override
    public String renderMulti(List<SeriesData> seriesList, ChartConfig config, String theme) {
        if (seriesList.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        this.svg = new RereSvgBuilder(sb);
        buildHeader(sb, config);
        themeManager = new ThemeManager(theme);
        applyTheme(themeManager);
        renderBackground(config);
        renderTitle(config);
        renderMultiSeries(sb, seriesList, config, themeManager);
        renderLegend(seriesList, config, themeManager);
        buildFooter(sb);
        return sb.toString();
    }

    /** 完整渲染（支持多序列叠加） */
    public void renderMultiSeries(StringBuilder sb, List<SeriesData> dataList,
                                  ChartConfig config, ThemeManager themeManager) {
        if (dataList.isEmpty()) return;
        String[] palette = themeManager.getColorPalette();
        config.logDroppedY = 0;

        double[] xRange = rangeX(dataList, config);
        double[] yRange = rangeY(dataList, 0, config);
        double[] y2Range = hasSecondaryY(dataList) ? rangeY(dataList, 1, config) : null;

        drawBoxOnly(config, xRange[0], xRange[1], yRange[0], yRange[1],
                 config.xlabel, config.ylabel);
        if (y2Range != null) {
            drawRightYAxis(config, y2Range[0], y2Range[1]);
        }

        // 按层级顺序绘制
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < dataList.size(); i++) order.add(i);
        order.sort(Comparator.comparingInt(idx -> layerOrder(dataList.get(idx))));
        for (int si : order) {
            SeriesData s = dataList.get(si);
            String t = s.type != null ? s.type : "line";
            double yMin = s.yAxisIndex == 0 ? yRange[0] : y2Range[0];
            double yMax = s.yAxisIndex == 0 ? yRange[1] : y2Range[1];
            PlotAxisScale yScale = s.yAxisIndex == 1 ? PlotAxisScale.LINEAR : config.yAxisScale;
            String color = resolveSeriesColor(s, si);

            if ("ci_band".equals(t)) {
                drawCiBand(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else if (isErrorBarType(t)) {
                drawErrorBars(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else if ("scatter".equals(t)) {
                drawScatter(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else if ("bubble".equals(t)) {
                drawBubble(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else if ("area".equals(t)) {
                drawArea(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else if ("step".equals(t)) {
                drawStep(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            } else {
                drawLine(s, config, xRange[0], xRange[1], yMin, yMax, yScale, color);
            }
        }
        // T8：log 轴丢弃标注
        if (config.logDroppedY > 0 && config.yAxisScale == com.yishape.lab.math.plot.PlotAxisScale.LOG) {
            double tx = config.paddingLeft + 8;
            double ty = config.paddingTop + 14;
            svg.text(tx, ty, com.yishape.lab.util.Messages.get("plot.log.dropped", config.logDroppedY))
               .cssClass("tick-label").fill("#b45309").done();
        }
    }

    private static boolean isErrorBarType(String t) {
        return t != null && "errorbar".equalsIgnoreCase(t);
    }

    private int layerOrder(SeriesData s) {
        String t = s.type != null ? s.type : "line";
        if ("ci_band".equals(t)) return 0;
        if ("area".equals(t)) return 1;
        if ("step".equals(t)) return 2;
        if ("line".equals(t)) return 3;
        if (isErrorBarType(t)) return 4;
        if ("scatter".equals(t)) return 5;
        return 3;
    }

    /** 右侧 Y 轴刻度与标签（副轴） */
    private void drawRightYAxis(ChartConfig config, double yMin, double yMax) {
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        double cBottom = config.height - config.paddingBottom;
        double cHeight = cBottom - cTop;
        int yTicks = Math.min(axisTickCount(config.height), 8);
        svg.line(cRight, cTop, cRight, cBottom).stroke(axisColor).strokeWidth(1).done();
        for (int i = 0; i <= yTicks; i++) {
            double y = cBottom - i * cHeight / yTicks;
            double val = yMin + i * (yMax - yMin) / yTicks;
            svg.text(cRight + 8, y + 4, formatTickLabel(val))
               .textAnchor("start").cssClass("tick-label").done();
            svg.line(cRight, y, cRight + 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }
        if (config.y2AxisLabel != null && !config.y2AxisLabel.isEmpty()) {
            int cy = (int) (cTop + cHeight / 2);
            int rx = config.width - 10;
            svg.text(rx, cy, config.y2AxisLabel)
               .textAnchor("middle").cssClass("axis-label")
               .transform(String.format("rotate(90, %d, %d)", rx, cy)).done();
        }
    }

    private boolean hasSecondaryY(List<SeriesData> data) {
        for (SeriesData s : data) if (s.yAxisIndex == 1) return true;
        return false;
    }

    private double[] rangeX(List<SeriesData> data, ChartConfig config) {
        double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
        for (SeriesData s : data) {
            double[] xd = s.xData();
            if (xd == null) continue;
            for (double v : xd) { min = Math.min(min, v); max = Math.max(max, v); }
        }
        return AxisScaleMapping.padRange(min, max, config.xAxisScale);
    }

    @SuppressWarnings("unchecked")
    private double[] rangeY(List<SeriesData> data, int yAxisIndex, ChartConfig config) {
        double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
        PlotAxisScale scale = yAxisIndex == 1 ? PlotAxisScale.LINEAR : config.yAxisScale;
        for (SeriesData s : data) {
            if (s.yAxisIndex != yAxisIndex) continue;
            double[] yd = s.yData();
            if (yd != null) {
                for (double v : yd) {
                    if (scale == PlotAxisScale.LOG && v <= 0) {
                        config.logDroppedY++;
                        continue;
                    }
                    min = Math.min(min, v);
                    max = Math.max(max, v);
                }
            }
            // 误差棒：Y 轴须包含 y±err，否则端帽会画出绘图区
            if (isErrorBarType(s.type) && yd != null) {
                IVector<Double> err = errorVector(s);
                if (err != null) {
                    for (int i = 0; i < yd.length && i < err.length(); i++) {
                        double yi = yd[i];
                        double e = err.get(i);
                        if (scale == PlotAxisScale.LOG && (yi - e <= 0 || yi + e <= 0)) continue;
                        min = Math.min(min, yi - e);
                        max = Math.max(max, yi + e);
                    }
                }
            }
            // For ci_band, also consider yLow/yHigh extra data
            if ("ci_band".equals(s.type) && s.extraData != null) {
                IVector<Double> lo = ciLow(s);
                IVector<Double> hi = ciHigh(s);
                if (lo != null) for (int i = 0; i < lo.length(); i++) {
                    double v = lo.get(i);
                    if (scale == PlotAxisScale.LOG && v <= 0) continue;
                    min = Math.min(min, v);
                }
                if (hi != null) for (int i = 0; i < hi.length(); i++) {
                    double v = hi.get(i);
                    if (scale == PlotAxisScale.LOG && v <= 0) continue;
                    max = Math.max(max, v);
                }
            }
        }
        return AxisScaleMapping.padRange(min, max, scale);
    }

    private double[] padRange(double min, double max) {
        if (min == Double.POSITIVE_INFINITY) return new double[]{0, 1};
        double margin = (max - min) * 0.1;
        if (margin == 0) margin = Math.abs(min) * 0.1;
        if (margin == 0) margin = 1;
        return new double[]{min - margin, max + margin};
    }

    /** 已单调时返回 null（按索引序）；否则返回排序索引。调用方必须处理 null。 */
    private List<Integer> sortedByX(SeriesData s) {
        double[] xd = s.xData();
        boolean sorted = true;
        for (int i = 1; i < xd.length; i++) {
            if (xd[i] < xd[i - 1]) {
                sorted = false;
                break;
            }
        }
        if (sorted) {
            return null;
        }
        List<Integer> ord = new ArrayList<>();
        for (int i = 0; i < xd.length; i++) ord.add(i);
        ord.sort(Comparator.<Integer>comparingDouble(i -> xd[i]).thenComparingInt(i -> i));
        return ord;
    }

    /** ord==null 时返回 0..n-1 恒等序。 */
    private static List<Integer> orIdentity(List<Integer> ord, int n) {
        if (ord != null) {
            return ord;
        }
        List<Integer> id = new ArrayList<>(n);
        for (int i = 0; i < n; i++) id.add(i);
        return id;
    }

    /**
     * 坐标输出 "%.1f"（Locale 无关，不走 String.format）。
     * line10k 热路径：每点一次 format 是主要开销之一。
     */
    private static void appendNum(StringBuilder d, double v) {
        if (Double.isNaN(v)) {
            d.append("NaN");
            return;
        }
        if (Double.isInfinite(v)) {
            d.append(v > 0 ? "Infinity" : "-Infinity");
            return;
        }
        if (v < 0) {
            d.append('-');
            v = -v;
        }
        long r = Math.round(v * 10.0);
        d.append(r / 10).append('.').append(r % 10);
    }

    /** 坐标输出必须点号小数（兼容旧调用点）。 */
    private static String fmt(double v) {
        StringBuilder sb = new StringBuilder(16);
        appendNum(sb, v);
        return sb.toString();
    }

    private void drawLine(SeriesData s, ChartConfig config,
                          double xMin, double xMax, double yMin, double yMax,
                          PlotAxisScale yScale, String color) {
        List<Integer> ord = sortedByX(s);
        double[] xd = s.xData();
        double[] yd = s.yData();
        if (xd == null || yd == null || xd.length == 0) return;
        int n = Math.min(xd.length, yd.length);
        StringBuilder d = new StringBuilder(n * 24);
        boolean moved = false;

        // 线性轴快路径：提升仿射变换，避免每点调用 dataToX/dataToY
        boolean fast = config.xAxisScale == PlotAxisScale.LINEAR && yScale == PlotAxisScale.LINEAR;
        double left = config.paddingLeft;
        double width = config.width - config.paddingLeft - config.paddingRight;
        double bottom = config.height - config.paddingBottom;
        double height = config.height - config.paddingTop - config.paddingBottom;
        double invX = (xMax > xMin) ? width / (xMax - xMin) : 0;
        double invY = (yMax > yMin) ? height / (yMax - yMin) : 0;

        if (ord == null) {
            for (int i = 0; i < n; i++) {
                if (yScale == PlotAxisScale.LOG && yd[i] <= 0) continue;
                double px = fast ? left + (xd[i] - xMin) * invX
                        : dataToX(config, xd[i], xMin, xMax);
                double py = fast ? bottom - (yd[i] - yMin) * invY
                        : dataToY(config, yd[i], yMin, yMax, yScale);
                d.append(moved ? "L" : "M");
                appendNum(d, px);
                d.append(' ');
                appendNum(d, py);
                moved = true;
            }
        } else {
            for (int k = 0; k < ord.size(); k++) {
                int i = ord.get(k);
                if (i >= n) break;
                if (yScale == PlotAxisScale.LOG && yd[i] <= 0) continue;
                double px = fast ? left + (xd[i] - xMin) * invX
                        : dataToX(config, xd[i], xMin, xMax);
                double py = fast ? bottom - (yd[i] - yMin) * invY
                        : dataToY(config, yd[i], yMin, yMax, yScale);
                d.append(moved ? "L" : "M");
                appendNum(d, px);
                d.append(' ');
                appendNum(d, py);
                moved = true;
            }
        }
        if (!moved) return;
        svg.path(d.toString()).stroke(color).strokeWidth(2)
           .fill("none").strokeLinecap("round").strokeLinejoin("round").done();
    }

    private void drawScatter(SeriesData s, ChartConfig config,
                             double xMin, double xMax, double yMin, double yMax,
                             PlotAxisScale yScale, String color) {
        double[] xd = s.xData();
        double[] yd = s.yData();
        if (xd == null || yd == null) return;
        int n = Math.min(xd.length, yd.length); // 长度不齐时截断，避免 AIOOBE
        int limit = config.maxScatterPoints;
        svg.g().fill(color).open();
        if (limit > 0 && n > limit) {
            // 像素桶降采样：每像素至多一点，防 10 万点 → 10 万 <circle> 的 DOM 爆炸
            java.util.HashSet<Long> seen = new java.util.HashSet<>();
            for (int i = 0; i < n; i++) {
                if (yScale == PlotAxisScale.LOG && yd[i] <= 0) continue;
                double px = dataToX(config, xd[i], xMin, xMax);
                double py = dataToY(config, yd[i], yMin, yMax, yScale);
                long key = ((long) Math.round(px) << 21) ^ (Math.round(py) & 0x1FFFFFL);
                if (seen.add(key)) {
                    svg.circle(px, py, 4).done();
                }
            }
        } else {
            for (int i = 0; i < n; i++) {
                if (yScale == PlotAxisScale.LOG && yd[i] <= 0) continue;
                double px = dataToX(config, xd[i], xMin, xMax);
                double py = dataToY(config, yd[i], yMin, yMax, yScale);
                svg.circle(px, py, 4).done();
            }
        }
        svg.gEnd();
    }

    @SuppressWarnings("unchecked")
    private void drawBubble(SeriesData s, ChartConfig config,
                           double xMin, double xMax, double yMin, double yMax,
                           PlotAxisScale yScale, String color) {
        IVector<Double> sizes = (IVector<Double>) s.extraData.get("sizes");
        double maxSize = 1;
        if (sizes != null) {
            for (int i = 0; i < sizes.length(); i++) maxSize = Math.max(maxSize, sizes.get(i));
        }
        int n = Math.min(s.x.length(), s.y != null ? s.y.length() : s.x.length());
        svg.g().fill(color).opacity(0.7).open();
        for (int i = 0; i < n; i++) {
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double py = dataToY(config, s.y.get(i), yMin, yMax, yScale);
            double r = sizes != null && i < sizes.length()
                ? Math.max(4, (sizes.get(i) / maxSize) * 30) : 8;
            svg.circle(px, py, r).done();
        }
        svg.gEnd();
    }

    private void drawArea(SeriesData s, ChartConfig config,
                           double xMin, double xMax, double yMin, double yMax,
                           PlotAxisScale yScale, String color) {
        List<Integer> ord = orIdentity(sortedByX(s), s.x != null ? s.x.length() : 0);
        if (ord.isEmpty()) return;
        double baselineY = dataToY(config, Math.max(0, yMin), yMin, yMax);
        StringBuilder path = new StringBuilder();
        for (int k = 0; k < ord.size(); k++) {
            int i = ord.get(k);
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double py = dataToY(config, s.y.get(i), yMin, yMax, yScale);
            path.append(k == 0 ? "M" : "L").append(fmt(px)).append(' ').append(fmt(py));
        }
        int last = ord.get(ord.size() - 1);
        int first = ord.get(0);
        path.append("L").append(fmt(dataToX(config, s.x.get(last), xMin, xMax))).append(' ').append(fmt(baselineY));
        path.append("L").append(fmt(dataToX(config, s.x.get(first), xMin, xMax))).append(' ').append(fmt(baselineY)).append(" Z");
        svg.path(path.toString()).fill(color).opacity(0.35).done();
        svg.path(path.toString()).fill("none").stroke(color).strokeWidth(2).done();
    }

    private void drawStep(SeriesData s, ChartConfig config,
                           double xMin, double xMax, double yMin, double yMax,
                           PlotAxisScale yScale, String color) {
        List<Integer> ord = orIdentity(sortedByX(s), s.x != null ? s.x.length() : 0);
        if (ord.isEmpty()) return;
        StringBuilder whole = new StringBuilder();
        for (int k = 0; k < ord.size(); k++) {
            int i = ord.get(k);
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double py = dataToY(config, s.y.get(i), yMin, yMax, yScale);
            if (k == 0) {
                whole.append("M").append(fmt(px)).append(' ').append(fmt(py));
            } else {
                int ip = ord.get(k - 1);
                double pxPrev = dataToX(config, s.x.get(ip), xMin, xMax);
                double pyPrev = dataToY(config, s.y.get(ip), yMin, yMax, yScale);
                // 单条 path 累积（曾每段一个 <path>，DOM 膨胀）
                whole.append('M').append(fmt(pxPrev)).append(' ').append(fmt(pyPrev))
                     .append('H').append(fmt(px))
                     .append('V').append(fmt(py));
            }
        }
        svg.g().stroke(color).strokeWidth(2).fill("none").strokeLinecap("round").open();
        svg.path(whole.toString()).done();
        svg.gEnd();
    }

    private void drawErrorBars(SeriesData s, ChartConfig config,
                                double xMin, double xMax, double yMin, double yMax,
                                PlotAxisScale yScale, String color) {
        IVector<Double> err = errorVector(s);
        if (err == null || s.x == null || s.y == null) return;
        @SuppressWarnings("unchecked")
        IVector<Double> errLo = s.extraData != null && s.extraData.get("yerrLo") instanceof IVector
                ? (IVector<Double>) s.extraData.get("yerrLo") : null;
        double cap = 5;
        svg.g().stroke(color).strokeWidth(1.25).open(); // 组提升到循环外
        for (int i = 0; i < s.x.length() && i < err.length() && i < s.y.length(); i++) {
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double up = err.get(i);
            double down = (errLo != null && i < errLo.length()) ? err.get(i) + errLo.get(i) : err.get(i);
            double pyTop = dataToY(config, s.y.get(i) + up, yMin, yMax, yScale);
            double pyBot = dataToY(config, s.y.get(i) - down, yMin, yMax, yScale);
            svg.line(px, pyTop, px, pyBot).done();
            svg.line(px - cap, pyTop, px + cap, pyTop).done();
            svg.line(px - cap, pyBot, px + cap, pyBot).done();
        }
        svg.gEnd();
    }

    @SuppressWarnings("unchecked")
    private IVector<Double> errorVector(SeriesData s) {
        if (s.extraData == null) return null;
        Object o = s.extraData.get("yerr");
        if (o == null) o = s.extraData.get("yErr");
        return o instanceof IVector ? (IVector<Double>) o : null;
    }

    @SuppressWarnings("unchecked")
    private IVector<Double> ciLow(SeriesData s) {
        Object o = s.extraData != null ? s.extraData.get("yLow") : null;
        return o instanceof IVector ? (IVector<Double>) o : null;
    }

    @SuppressWarnings("unchecked")
    private IVector<Double> ciHigh(SeriesData s) {
        Object o = s.extraData != null ? s.extraData.get("yHigh") : null;
        return o instanceof IVector ? (IVector<Double>) o : null;
    }

    private void drawCiBand(SeriesData s, ChartConfig config,
                             double xMin, double xMax, double yMin, double yMax,
                             PlotAxisScale yScale, String color) {
        IVector<Double> lo = ciLow(s), hi = ciHigh(s);
        if (lo == null || hi == null || s.x == null) return;
        List<Integer> ord = orIdentity(sortedByX(s), s.x.length());
        if (ord.isEmpty()) return;
        StringBuilder path = new StringBuilder();
        for (int k = 0; k < ord.size(); k++) {
            int i = ord.get(k);
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double pyHi = dataToY(config, hi.get(i), yMin, yMax, yScale);
            path.append(k == 0 ? "M" : "L").append(fmt(px)).append(' ').append(fmt(pyHi));
        }
        for (int k = ord.size() - 1; k >= 0; k--) {
            int i = ord.get(k);
            double px = dataToX(config, s.x.get(i), xMin, xMax);
            double pyLo = dataToY(config, lo.get(i), yMin, yMax, yScale);
            path.append("L").append(fmt(px)).append(' ').append(fmt(pyLo));
        }
        path.append(" Z");
        svg.path(path.toString()).fill(color).opacity(0.22).done();
    }
}
