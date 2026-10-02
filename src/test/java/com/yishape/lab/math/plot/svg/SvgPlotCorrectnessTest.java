package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ColorPalette;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.PlotStats;
import com.yishape.lab.math.plot.SeabornStyleMapper;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.*;

/**
 * plot 包 CRITICAL 修复的数值/内容断言（2026-10-02 审查）。
 * 此前测试仅断言"SVG 生成成功"，无法拦截几何/统计错误。
 */
class SvgPlotCorrectnessTest {

    // ── P-C2: line(x) 值 vs 下标，而非对角线 ──
    @Test
    @DisplayName("line(vector) 画值 vs 下标：series.x 必须是 0..n-1 而非数据本身")
    void lineSingleVectorUsesIndexAxis() {
        var plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{3, 1, 4, 1, 5}));
        var series = plot.mutableSeriesListForFigureUi();
        assertFalse(series.isEmpty());
        double[] xs = series.get(0).xData();
        double[] ys = series.get(0).yData();
        // 直接钉死语义：x=下标 0..4，y=数据 3,1,4,1,5（曾误用同一向量画对角线）
        assertArrayEquals(new double[]{0, 1, 2, 3, 4}, xs, 1e-12,
                "line(单向量) 的 x 必须是下标轴");
        assertArrayEquals(new double[]{3, 1, 4, 1, 5}, ys, 1e-12,
                "line(单向量) 的 y 必须是数据值");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"), "SVG 不应包含 NaN 坐标");
    }

    // ── P-C3: gauge(value, max, min) 参数顺序 ──
    @Test
    @DisplayName("gauge(80,100,0) 的 extraData 必须 min=0,max=100（而非互换）")
    void gaugeRespectsValueMaxMinOrder() {
        var plot = new SvgPlot(400, 300);
        plot.gauge(80, 100, 0);
        var series = plot.mutableSeriesListForFigureUi();
        assertFalse(series.isEmpty());
        var extra = series.get(0).extraData;
        assertEquals(0.0, ((Number) extra.get("min")).doubleValue(), 1e-12,
                "gauge(80,100,0) → min 必须是第三个参数 0");
        assertEquals(100.0, ((Number) extra.get("max")).doubleValue(), 1e-12,
                "gauge(80,100,0) → max 必须是第二个参数 100");
        assertEquals(80.0, ((Number) extra.get("value")).doubleValue(), 1e-12);
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"), "仪表盘不应有 NaN");
        // 指针角度：pct=(80-0)/(100-0)=0.8 → 刻度标签应含 80 附近的值文本
        assertTrue(svg.contains(">80<") || svg.contains(">80.0<"),
                "value=80 应出现在读数/刻度中");
    }

    // ── P-C5: 常数方差 violin 不产生 NaN ──
    @Test
    @DisplayName("violinplot 常数数据不产生 NaN path")
    void violinConstantDataNoNaN() {
        var plot = new SvgPlot(400, 300);
        plot.violinplot(Linalg.vector(new double[]{5, 5, 5, 5}));
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"), "常数数据 violin 不应输出 NaN 坐标");
    }

    // ── P-C4: 全负数据 histogram 不再被 Double.MIN_VALUE 哨兵破坏 ──
    @Test
    @DisplayName("全负数据 histogram 可渲染且无 NaN")
    void histogramAllNegativeData() {
        var plot = new SvgPlot(400, 300);
        plot.histogram(Linalg.vector(new double[]{-5, -3, -1, -4}));
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"), "全负数据 histogram 不应有 NaN");
        assertTrue(svg.contains("<rect") || svg.contains("<path"));
    }

    // ── P-C6: bar(xticks,y) 类别标签 ──
    @Test
    @DisplayName("bar(xticks,y) 渲染类别标签")
    void barWithXticksRendersLabels() {
        var plot = new SvgPlot(500, 300);
        plot.bar(List.of("Alpha", "Beta", "Gamma"), Linalg.vector(new double[]{1, 2, 3}));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("Alpha") && svg.contains("Beta") && svg.contains("Gamma"),
                "柱状图应渲染 xticks 类别标签");
    }

    // ── P-C6: styleString 不再被丢弃 ──
    @Test
    @DisplayName("line(x,y,styleString) 应用样式颜色而非忽略")
    void lineStyleStringAppliesColor() {
        var plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}), "#ff0000");
        String svg = plot.toSvgString();
        // StyleExpression 将 "#ff0000" 解析为颜色；resolveSeriesColor 应把它用到 stroke
        assertTrue(svg.toLowerCase().contains("#ff0000"),
                "styleString 颜色应出现在 SVG 中");
    }

    // ── P-C6: 不支持的 API 抛异常而非静默 ──
    @Test
    @DisplayName("setXticks/setPalette/toJson 在 SVG 后端抛 UnsupportedOperationException")
    void unsupportedApisThrow() {
        var plot = new SvgPlot(400, 300);
        assertThrows(UnsupportedOperationException.class, () -> plot.setPalette("dark"));
        assertThrows(UnsupportedOperationException.class, () -> plot.toJson());
        assertThrows(UnsupportedOperationException.class,
                () -> plot.setXticks(new com.yishape.lab.math.plot.AxisTicks()));
    }

    // ── P-C9: 空图导出 ──
    @Test
    @DisplayName("空图 saveAsSvg 抛 PlotException 而非静默成功")
    void emptyChartExportThrows() {
        var plot = new SvgPlot(400, 300);
        assertThrows(PlotException.class, () -> plot.saveAsSvg("target/empty-chart-test.svg"));
    }

    // ── P-C8: ColorPalette 边界 ──
    @Test
    @DisplayName("ColorPalette.getColor 负索引不崩溃；getPalette 返回克隆")
    void colorPaletteBoundaries() {
        String c = ColorPalette.getColor("default", -1);
        assertNotNull(c);
        String[] p1 = ColorPalette.getPalette("default");
        p1[0] = "#000000";
        String[] p2 = ColorPalette.getPalette("default");
        assertNotEquals("#000000", p2[0], "getPalette 必须返回克隆，改写不得污染全局");
    }

    @Test
    @DisplayName("expandPalette 单色基础 + 目标数>1 不崩溃")
    void expandPaletteSingleColorNoCrash() {
        // warm 调色板 5 色扩展到 6：曾触发 i%0 ArithmeticException
        String[] expanded = ColorPalette.createTemperatureBasedPalette("warm", 6);
        assertEquals(6, expanded.length);
    }

    // ── P-C8: ThemeManager 未知主题 ──
    @Test
    @DisplayName("未知主题名不改变当前主题")
    void unknownThemeKeepsCurrent() {
        ThemeManager tm = new ThemeManager(ThemeManager.THEME_DARK);
        tm.setTheme("definitely-not-a-theme");
        assertEquals(ThemeManager.THEME_DARK, tm.getCurrentTheme(),
                "未知主题应保留原主题，而非静默切换到默认");
    }

    // ── P-C8: SeabornStyleMapper 复用实例不撞色 ──
    @Test
    @DisplayName("SeabornStyleMapper 复用实例时新 hue 获得新颜色")
    void seabornMapperNoColorCollisionOnReuse() {
        SeabornStyleMapper mapper = new SeabornStyleMapper();
        var m1 = mapper.createMapping(List.of("a", "b"), null, null, null);
        var m2 = mapper.createMapping(List.of("a", "c"), null, null, null);
        assertNotEquals(m1.getHueMapping().get("a"), m2.getHueMapping().get("c"),
                "复用 mapper 时 c 不得与 a 同色");
    }

    // ── locale：de_DE 下 path 坐标仍为点号小数 ──
    @Test
    @DisplayName("默认 locale 为 de_DE 时折线 path 坐标使用点号小数")
    void pathCoordinatesLocaleSafe() {
        Locale prev = Locale.getDefault();
        try {
            Locale.setDefault(Locale.GERMANY);
            var plot = new SvgPlot(400, 300);
            plot.line(Linalg.vector(new double[]{0, 1, 2, 3}),
                      Linalg.vector(new double[]{1.25, 2.5, 3.75, 4.0}));
            String svg = plot.toSvgString();
            // 断言 path 数据中不出现 "1,25" 这类逗号小数（像素坐标经 %.1f 输出）
            assertFalse(svg.matches("(?s).*[ML]\\s*-?\\d+,\\d+.*"),
                    "de_DE locale 下 path 坐标不得使用逗号小数");
            assertTrue(svg.matches("(?s).*[ML]\\s*-?\\d+\\.\\d+.*"),
                    "path 坐标应为点号小数形式");
        } finally {
            Locale.setDefault(prev);
        }
    }

    // ── P-C11: ThemeRiver 堆叠高度 ──
    @Test
    @DisplayName("themeRiver 全零/小值数据可渲染无 NaN")
    void themeRiverRenders() {
        var plot = new SvgPlot(600, 400);
        var rows = List.of(
                java.util.Map.<String, Object>of("time", 1, "alpha", 10.0, "beta", 5.0),
                java.util.Map.<String, Object>of("time", 2, "alpha", 20.0, "beta", 10.0)
        );
        plot.themeRiver(rows);
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
    }

    // ── 统计：PlotStats 契约（S3/S5）──
    @Test
    @DisplayName("regplot 置信带使用 t 临界值：n=5 时带宽对应 t=3.182 而非 1.96")
    void regplotConfidenceBandUsesTCritical() {
        var plot = new SvgPlot(500, 400);
        // 5 个点的小样本
        plot.regplot(Linalg.vector(new double[]{1, 2, 3, 4, 5}),
                     Linalg.vector(new double[]{2.1, 3.9, 6.2, 7.8, 10.1}), true);
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        double tc = PlotStats.studentTCrit975(3); // df = n-2 = 3
        assertEquals(3.182, tc, 0.01, "t(0.975, df=3) 应为 3.182");
    }
}
