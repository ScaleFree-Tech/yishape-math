package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * log nice-ticks / candlestick 对齐 / 空数据守卫（2026-10-02 审查 DEFERRED 批次）。
 */
class NiceTicksAndGuardsTest {

    // ── NiceTicks ──
    @Test
    @DisplayName("线性 nice ticks：[0,1] 出 0/0.25/0.5/0.75/1 或 1-2-5 友好值，不出 0.333")
    void linearTicksAreNice() {
        double[] ts = NiceTicks.linear(0, 1, 5);
        assertTrue(ts.length >= 2);
        for (double v : ts) {
            // 1-2-5 系数 × 10^k：小数部分应为 0, .25?, 实际 1-2-5 只有 .0/.2/.5 —— 0..1 step=0.2 → 0,0.2,...,1
            double frac = Math.abs(v - Math.round(v));
            assertTrue(frac < 1e-9 || Math.abs(frac - 0.2) < 1e-9 || Math.abs(frac - 0.5) < 1e-9
                    || Math.abs(v - Math.round(v * 4) / 4.0) < 1e-9,
                    "non-nice tick: " + v);
        }
        // 不得出现 1/3 类
        for (double v : ts) {
            assertNotEquals(1.0 / 3.0, v, 1e-6);
            assertNotEquals(2.0 / 3.0, v, 1e-6);
        }
    }

    @Test
    @DisplayName("线性 nice ticks 覆盖数据范围")
    void linearTicksCoverRange() {
        double[] ts = NiceTicks.linear(2.3, 9.7, 6);
        assertTrue(ts[0] <= 2.3 + 1e-9);
        assertTrue(ts[ts.length - 1] >= 9.7 - 1e-9);
    }

    @Test
    @DisplayName("log nice ticks 为 1/2/5×10^k，非几何插值")
    void logTicksAreDecadeAligned() {
        double[] ts = NiceTicks.log(2, 500, 6);
        assertTrue(ts.length >= 2);
        for (double v : ts) {
            double logv = Math.log10(v);
            double frac = logv - Math.floor(logv);
            // 1→0, 2→log10(2)≈0.301, 5→log10(5)≈0.699
            boolean ok = frac < 1e-9
                    || Math.abs(frac - Math.log10(2)) < 1e-9
                    || Math.abs(frac - Math.log10(5)) < 1e-9;
            assertTrue(ok, "non-decade tick: " + v);
        }
        // 应包含 10 的幂
        boolean hasTen = false;
        for (double v : ts) {
            if (Math.abs(v - 10) < 1e-9 || Math.abs(v - 100) < 1e-9) hasTen = true;
        }
        assertTrue(hasTen, "log ticks should include a decade, got " + java.util.Arrays.toString(ts));
    }

    @Test
    @DisplayName("AxisScaleMapping.ticks 按 scale 分派")
    void axisScaleMappingDispatches() {
        double[] lin = AxisScaleMapping.ticks(0, 10, 5, PlotAxisScale.LINEAR);
        double[] log = AxisScaleMapping.ticks(1, 1000, 5, PlotAxisScale.LOG);
        assertTrue(lin[0] <= 0 + 1e-9);
        assertTrue(log[log.length - 1] >= 1000 - 1e-9);
        // log 轴刻度应含 10 的幂
        boolean decade = false;
        for (double v : log) {
            if (Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9) decade = true;
        }
        assertTrue(decade);
    }

    // ── candlestick 对齐 ──
    @Test
    @DisplayName("candlestick 渲染 dates 标签且无 NaN")
    void candlestickRendersDateLabels() {
        IMatrix<Double> ohlc = Linalg.matrix(new double[][]{
            {10, 12, 9, 13},
            {12, 11, 10, 14},
            {11, 15, 11, 16},
            {15, 14, 12, 17},
            {14, 18, 13, 19}
        });
        var plot = new SvgPlot(600, 400);
        plot.candlestick(ohlc, List.of("D1", "D2", "D3", "D4", "D5"));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("D1") && svg.contains("D5"),
                "dates 标签应渲染（曾被完全丢弃）");
        assertFalse(svg.contains("NaN"));
    }

    @Test
    @DisplayName("空 OHLC 矩阵不崩溃")
    void candlestickEmptyMatrixSafe() {
        IMatrix<Double> empty = Linalg.matrix(new double[][]{});
        var plot = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> plot.candlestick(empty).toSvgString());
    }

    // ── 空数据守卫 ──
    @Test
    @DisplayName("boxplot 空向量不抛 AIOOBE")
    void boxplotEmptySafe() {
        var plot = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> plot.boxplot(Linalg.vector(new double[0])).toSvgString());
    }

    @Test
    @DisplayName("violinplot 空向量不抛 AIOOBE")
    void violinEmptySafe() {
        var plot = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> plot.violinplot(Linalg.vector(new double[0])).toSvgString());
    }

    @Test
    @DisplayName("qqplot 空/单点数据渲染占位而非 NaN")
    void qqplotDegenerateSafe() {
        SvgPlot p1 = new SvgPlot(400, 300);
        p1.qqplot(Linalg.vector(new double[0]));
        String s1 = assertDoesNotThrow(p1::toSvgString);
        assertFalse(s1.contains("NaN"));

        SvgPlot p2 = new SvgPlot(400, 300);
        p2.qqplot(Linalg.vector(new double[]{5}));
        String s2 = assertDoesNotThrow(p2::toSvgString);
        assertFalse(s2.contains("NaN"));
    }

    @Test
    @DisplayName("regplot n<2 抛 PlotException 而非除零")
    void regplotInsufficientDataThrows() {
        var plot = new SvgPlot(400, 300);
        assertThrows(PlotException.class,
                () -> plot.regplot(Linalg.vector(new double[]{1}), Linalg.vector(new double[]{2}), true));
    }

    @Test
    @DisplayName("histogram 空向量安全")
    void histogramEmptySafe() {
        var plot = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> plot.histogram(Linalg.vector(new double[0])).toSvgString());
    }

    @Test
    @DisplayName("radar 两点数据渲染占位而非退化弦")
    void radarTwoPointsPlaceholder() {
        var plot = new SvgPlot(400, 300);
        plot.radar(new com.yishape.lab.math.linalg.IVector[]{
            Linalg.vector(new double[]{1, 2})
        }, List.of("A", "B"));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("at least 3") || svg.contains("<polygon"),
                "应渲染占位提示或安全输出");
        assertFalse(svg.contains("NaN"));
    }

    @Test
    @DisplayName("sankey 字符串节点名不崩溃")
    void sankeyStringNodeRefsSafe() {
        var plot = new SvgPlot(600, 400);
        var nodes = List.of(
                java.util.Map.<String, Object>of("name", "A"),
                java.util.Map.<String, Object>of("name", "B")
        );
        var links = List.of(
                java.util.Map.<String, Object>of("source", "A", "target", "B", "value", 10.0)
        );
        assertDoesNotThrow(() -> plot.sankey(nodes, links).toSvgString());
    }

    @Test
    @DisplayName("pie 负值/全零数据可渲染且无 NaN")
    void pieDegenerateSafe() {
        var p1 = new SvgPlot(400, 300);
        String s1 = assertDoesNotThrow(() -> p1.pie(Linalg.vector(new double[]{3, -1, 2})).toSvgString());
        assertFalse(s1.contains("NaN"));

        var p2 = new SvgPlot(400, 300);
        String s2 = assertDoesNotThrow(() -> p2.pie(Linalg.vector(new double[]{0, 0, 0})).toSvgString());
        assertFalse(s2.contains("NaN"));
    }

    @Test
    @DisplayName("log 轴线图：刻度标签为十进制友好值")
    void logAxisLineChartHasDecadeTicks() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.line(Linalg.vector(new double[]{1, 10, 100, 1000}),
                  Linalg.vector(new double[]{1, 2, 3, 4}));
        // IPlot.yscale 返回接口类型；直接在 SvgPlot 上设置以保留 toSvgString
        plot.yscale(PlotAxisScale.LOG);
        String svg = ((SvgPlot) plot.yscale(PlotAxisScale.LOG)).toSvgString();
        // 十进制刻度应产生 "100" 或 "1e2" 形式标签，而非 5.62/15.85 几何插值
        assertTrue(svg.contains("100") || svg.contains("1e+02") || svg.contains("1E+02"),
                "log 轴应出现十进制刻度标签");
        assertFalse(svg.contains("5.62"), "不应出现几何插值刻度 5.62");
        assertFalse(svg.contains("NaN"));
    }
}
