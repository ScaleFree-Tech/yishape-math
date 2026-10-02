package com.yishape.lab.math.plot.svg.renderers;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.AxisScaleMapping;
import com.yishape.lab.math.plot.svg.NiceTicks;

import java.util.List;

/**
 * K线图SVG渲染器（涨红跌绿）。
 * <p>2026-10-02 修复：X 轴改为蜡烛中心类别轴（曾用 drawAxes(0,n-1) 数值轴，
 * 刻度与蜡烛错位且 dates 标签被丢弃）；Y 轴用与蜡烛同源的 nice 价格刻度。</p>
 */
public class SvgCandlestickRenderer extends AbstractSvgChartRenderer {

    private static final String RISE_COLOR = "#c45b5b"; // 涨
    private static final String FALL_COLOR = "#4d8f72";  // 跌

    @Override
    protected void renderSvgContent(StringBuilder sb, SeriesData series,
                                   ChartConfig config, ThemeManager themeManager) {
        @SuppressWarnings("unchecked")
        IMatrix<Double> matrix = (IMatrix<Double>) series.extraData.get("matrixData");
        if (matrix == null || matrix.getColNum() < 4) return;

        int n = matrix.getRowNum();
        if (n == 0) return;

        double chartWidth = config.width - config.paddingLeft - config.paddingRight;
        double candleWidth = chartWidth / n * 0.8;
        double spacing = chartWidth / n;

        double minPrice = Double.MAX_VALUE, maxPrice = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            minPrice = Math.min(minPrice, matrix.get(i, 2));
            maxPrice = Math.max(maxPrice, matrix.get(i, 3));
        }

        double[] axis = niceAxis(minPrice, maxPrice, 6);
        double lo = axis[0], hi = axis[1], step = axis[2];
        double chartHeight = config.height - config.paddingTop - config.paddingBottom;
        double cLeft = config.paddingLeft, cBottom = config.height - config.paddingBottom;

        // ── Y 轴：与蜡烛同源的 nice 价格刻度（尊重 yscale）──────────
        drawCandleYAxis(config, lo, hi, step, cLeft, cBottom, chartHeight);

        // ── X 轴：蜡烛中心类别轴 + dates 标签 ──────────────────────
        List<String> labels = series.labels;
        for (int i = 0; i < n; i++) {
            double cx = cLeft + i * spacing + spacing * 0.5; // 蜡烛中心 = (i+0.5)/n
            svg.line(cx, cBottom, cx, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
            String label = (labels != null && i < labels.size() && labels.get(i) != null)
                    ? labels.get(i) : String.valueOf(i);
            // 标签过密时隔位绘制
            if (n <= 16 || i % Math.max(1, n / 12) == 0 || i == n - 1) {
                svg.text(cx, cBottom + 16, label)
                   .textAnchor("middle").cssClass("tick-label").done();
            }
        }
        svg.line(cLeft, cBottom, cLeft + chartWidth, cBottom).stroke(axisColor).strokeWidth(1).done();
        svg.line(cLeft, cBottom - chartHeight, cLeft, cBottom).stroke(axisColor).strokeWidth(1).done();
        appendAxisTitleLabels(config);

        // ── 蜡烛体（中心对齐 X 类别）──────────────────────────────
        for (int i = 0; i < n; i++) {
            double open = matrix.get(i, 0), close = matrix.get(i, 1);
            double low = matrix.get(i, 2), high = matrix.get(i, 3);
            boolean rising = close >= open;
            String color = rising ? RISE_COLOR : FALL_COLOR;

            double bodyX = cLeft + i * spacing + (spacing - candleWidth) / 2;
            double bodyCx = bodyX + candleWidth / 2;
            double openY = dataToY(config, open, lo, hi);
            double closeY = dataToY(config, close, lo, hi);
            double lowY = dataToY(config, low, lo, hi);
            double highY = dataToY(config, high, lo, hi);

            // Wick (high-low line)
            svg.line(bodyCx, highY, bodyCx, lowY)
               .stroke(color).strokeWidth(1.15).done();

            // Body
            double bodyTop = Math.min(openY, closeY);
            double bodyH = Math.max(3.0, Math.abs(closeY - openY));
            svg.rect(bodyX, bodyTop, candleWidth, bodyH)
               .fill(color).stroke(color).strokeWidth(1).done();
        }
    }

    /** Y 轴：网格 + nice 价格刻度标签，位置经 dataToY（与蜡烛同一映射） */
    private void drawCandleYAxis(ChartConfig config, double lo, double hi, double step,
                                 double cLeft, double cBottom, double chartHeight) {
        double cRight = config.width - config.paddingRight;
        double cTop = config.paddingTop;
        // 刻度 = lo, lo+step, …, hi（与 niceAxis 同源，保证标签落在网格线上）
        java.util.List<Double> vals = new java.util.ArrayList<>();
        if (step > 0) {
            for (double v = lo; v <= hi + step * 1e-9; v += step) {
                vals.add(NiceTicksClean(v, step));
            }
        }
        if (vals.isEmpty()) {
            vals.add(lo);
            vals.add(hi);
        }
        if (config.showGrid) {
            svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
            for (double v : vals) {
                double y = AxisScaleMapping.toScreenY(config, v, lo, hi, config.yAxisScale);
                svg.line(cLeft, y, cRight, y).done();
            }
            svg.gEnd();
        }
        for (double v : vals) {
            double y = AxisScaleMapping.toScreenY(config, v, lo, hi, config.yAxisScale);
            svg.text(cLeft - 6, y + 4, formatTickLabel(v))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }
    }

    private static double NiceTicksClean(double v, double step) {
        int decimals = Math.max(0, (int) -Math.floor(Math.log10(step)) + 1);
        double p = Math.pow(10.0, Math.min(decimals, 15));
        return Math.round(v * p) / p;
    }

    private double[] niceAxis(double dataMin, double dataMax, int targetDivisions) {
        if (!Double.isFinite(dataMin) || !Double.isFinite(dataMax)) return new double[]{0.0, 1.0, 0.2};
        if (dataMax < dataMin) { double t = dataMin; dataMin = dataMax; dataMax = t; }
        if (dataMax - dataMin < 1e-15) {
            double pad = Math.abs(dataMax) > 1e-6 ? Math.abs(dataMax) * 0.08 : 0.5;
            return new double[]{dataMax - pad, dataMax + pad, pad / 2};
        }
        double span = dataMax - dataMin;
        double rawStep = span / Math.max(2, targetDivisions - 1);
        double exp = Math.floor(Math.log10(rawStep));
        double pow = Math.pow(10.0, exp);
        double err = rawStep / pow;
        double nf = err <= 1.0 ? 1.0 : err <= 2.0 ? 2.0 : err <= 5.0 ? 5.0 : 10.0;
        double step = nf * pow;
        double axisLo = Math.floor(dataMin / step) * step;
        double axisHi = Math.ceil(dataMax / step) * step;
        if (axisHi <= axisLo) axisHi = axisLo + step;
        return new double[]{axisLo, axisHi, step};
    }
}
