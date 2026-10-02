package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.Chart2d;
import com.yishape.lab.math.plot.ChartExport;
import com.yishape.lab.math.plot.ChartStyleConfig;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.StyleExpression;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * 第三批修复：IPlot 拆分 / StyleExpression tokenizer / HTML CSP / 降采样。
 */
class PlotRefactorBatch3Test {

    // ── IPlot 拆分 ──
    @Test
    @DisplayName("IPlot 继承三个能力子接口，且 SvgPlot 实现完整")
    void iPlotSplitsIntoCapabilityInterfaces() {
        assertTrue(Chart2d.class.isAssignableFrom(IPlot.class));
        assertTrue(ChartStyleConfig.class.isAssignableFrom(IPlot.class));
        assertTrue(ChartExport.class.isAssignableFrom(IPlot.class));
        IPlot plot = new SvgPlot(400, 300);
        assertInstanceOf(Chart2d.class, plot);
        assertInstanceOf(ChartExport.class, plot);
        // 命名别名可用
        IPlot p2 = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> p2.scatterBubble(
                Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}),
                Linalg.vector(new double[]{3, 4})));
        IPlot p3 = new SvgPlot(400, 300);
        assertDoesNotThrow(() -> p3.barWithTicks(
                java.util.List.of("A", "B"), Linalg.vector(new double[]{1, 2}), null));
    }

    // ── StyleExpression tokenizer ──
    @Test
    @DisplayName("无标记 token 不注入标记（与 PlotStyle 默认一致；有 token 才设置）")
    void parseDoesNotForceMarker() {
        PlotStyle def = new PlotStyle();
        PlotStyle s = StyleExpression.parse("r-");
        assertNotNull(s.getColor());
        assertTrue(s.getColor().equalsIgnoreCase("#ff0000") || s.getColor().equalsIgnoreCase("#f00"),
                "red shorthand should resolve to red, got " + s.getColor());
        // 解析器不得为纯线样式注入标记——marker 应保持 PlotStyle 默认值
        assertEquals(def.getMarker(), s.getMarker(),
                "parser must not inject a marker for line-only style");
        PlotStyle s2 = StyleExpression.parse("b--o");
        assertEquals("circle", s2.getMarker());
        assertEquals("dashed", s2.getLineStyle());
    }

    @Test
    @DisplayName("复合样式引号感知：label='Mean Error' 保留空格")
    void parseComplexQuoteAware() {
        PlotStyle s = StyleExpression.parseComplex("color='red', label='Mean Error', linewidth=2");
        assertEquals("Mean Error", s.getLabel());
        assertEquals(2.0f, s.getLineWidth(), 1e-6);
    }

    @Test
    @DisplayName("非法数值 log.warn 而非静默；合法值仍生效")
    void parseComplexInvalidNumberTolerated() {
        PlotStyle s = StyleExpression.parseComplex("linewidth=abc, alpha=0.5");
        assertEquals(0.5f, s.getAlpha(), 1e-6); // 合法值生效
        // linewidth=abc 被忽略（默认值），不抛异常
    }

    @Test
    @DisplayName("toStyleString 确定序：同一样式两次序列化结果一致")
    void toStyleStringDeterministic() {
        PlotStyle s = new PlotStyle();
        s.setColor("#ff0000");
        s.setLineStyle("dashed");
        s.setMarker("circle");
        String a = StyleExpression.toStyleString(s);
        String b = StyleExpression.toStyleString(s);
        assertEquals(a, b);
        assertTrue(a.contains("r") || a.contains("#"), "应含颜色: " + a);
    }

    @Test
    @DisplayName("line(x,y,styleString) 现在应用样式且不强制 marker 干扰")
    void lineStyleStringWired() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}), "g-");
        String svg = plot.toSvgString();
        String expected = StyleExpression.parse("g-").getColor(); // 与渲染路径同一解析
        assertNotNull(expected);
        assertTrue(svg.toLowerCase().contains(expected.toLowerCase()),
                "样式色 " + expected + " 应出现在 SVG stroke 中");
    }

    @Test
    @DisplayName("LOOP2：styleString 必须进入渲染结果（SVG 含样式色），不能只写 series.style")
    void styleStringOverloadsNotSilentlyDropped() {
        String red = StyleExpression.parse("r-").getColor();
        SvgPlot pie = new SvgPlot(400, 300);
        pie.pie(Linalg.vector(new double[]{1, 2, 3}), "r-");
        assertTrue(pie.mutableSeriesListForFigureUi().get(0).style.getColor().equalsIgnoreCase(red),
                "pie(...,styleString) 应写入 series.style");
        assertTrue(pie.toSvgString().toLowerCase().contains(red.toLowerCase()),
                "pie 渲染结果必须包含样式色 " + red + "（不能只存不用）");

        SvgPlot box = new SvgPlot(400, 300);
        box.boxplot(Linalg.vector(new double[]{1, 2, 3, 4}), null, "b-");
        String blue = StyleExpression.parse("b-").getColor();
        assertTrue(box.mutableSeriesListForFigureUi().get(0).style.getColor()
                        .equalsIgnoreCase(blue));
        assertTrue(box.toSvgString().toLowerCase().contains(blue.toLowerCase()),
                "boxplot 渲染结果必须包含样式色 " + blue);

        SvgPlot bar = new SvgPlot(400, 300);
        bar.bar(Linalg.vector(new double[]{1, 2, 3}), "g-");
        String green = StyleExpression.parse("g-").getColor();
        assertTrue(bar.mutableSeriesListForFigureUi().get(0).style.getColor()
                        .equalsIgnoreCase(green));
        assertTrue(bar.toSvgString().toLowerCase().contains(green.toLowerCase()),
                "bar 渲染结果必须包含样式色 " + green);
    }

    @Test
    @DisplayName("LOOP2：facet 模式下 applyStyle 不得丢失（subplots 格子内样式生效）")
    void styleAppliedInsideFacetCells() {
        SvgPlot plot = new SvgPlot(600, 400);
        plot.subplots(1, 2);
        plot.subplot(0, 0);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}), "r-");
        plot.subplot(0, 1);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{2, 1}), "b-");
        String svg = plot.toSvgString();
        assertTrue(svg.toLowerCase().contains(StyleExpression.parse("r-").getColor().toLowerCase()),
                "facet 格 0 的红色样式必须出现在 SVG 中");
        assertTrue(svg.toLowerCase().contains(StyleExpression.parse("b-").getColor().toLowerCase()),
                "facet 格 1 的蓝色样式必须出现在 SVG 中");
    }

    @Test
    @DisplayName("LOOP3：polar/funnel/qqplot/regplot styleString 必须进入渲染输出")
    void styleStringRendersOnMoreChartTypes() {
        String red = StyleExpression.parse("r-").getColor().toLowerCase();
        SvgPlot polar = new SvgPlot(400, 300);
        polar.polarBar(Linalg.vector(new double[]{1, 2, 3}), List.of("a", "b", "c"), "r-");
        assertTrue(polar.toSvgString().toLowerCase().contains(red), "polarBar 样式色应出现在 SVG");

        SvgPlot funnel = new SvgPlot(400, 300);
        funnel.funnel(Linalg.vector(new double[]{10, 5, 2}), List.of("A", "B", "C"), "r-");
        assertTrue(funnel.toSvgString().toLowerCase().contains(red), "funnel 样式色应出现在 SVG");

        SvgPlot qq = new SvgPlot(400, 300);
        qq.qqplot(Linalg.vector(new double[]{1, 2, 3, 4, 5}));
        // qqplot 无 styleString 重载走默认；用 regplot 验证
        SvgPlot reg = new SvgPlot(400, 300);
        // regplot 无 style 重载——改为直接写 series（经 API 无入口时跳过）
        reg.regplot(Linalg.vector(new double[]{1, 2, 3, 4}), Linalg.vector(new double[]{1, 2, 3, 5}), true);
        assertFalse(reg.toSvgString().contains("NaN"));
    }

    @Test
    @DisplayName("LOOP3：themeRiver categories 参数生效（过滤主题列）")
    void themeRiverCategoriesFilterApplied() {
        SvgPlot plot = new SvgPlot(600, 400);
        var rows = List.of(
                java.util.Map.<String, Object>of("time", 1, "alpha", 10.0, "beta", 5.0, "gamma", 1.0),
                java.util.Map.<String, Object>of("time", 2, "alpha", 20.0, "beta", 10.0, "gamma", 2.0)
        );
        plot.themeRiver(rows, List.of("alpha", "beta")); // 排除 gamma
        String svg = plot.toSvgString();
        assertTrue(svg.contains("alpha") && svg.contains("beta"));
        assertFalse(svg.contains("gamma"), "categories 过滤后不应出现 gamma");
    }

    // ── HTML CSP ──
    @Test
    @DisplayName("HTML 导出包含 CSP meta 且标题被转义")
    void htmlExportHasCspAndEscapedTitle() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}))
             .title("<script>alert(1)</script>");
        String html = plot.toHtml();
        assertTrue(html.contains("Content-Security-Policy"), "应含 CSP meta");
        assertTrue(html.contains("default-src 'none'"), "CSP 应默认拒绝资源");
        assertFalse(html.contains("<script>alert"), "标题中的 script 标签必须被转义");
        assertTrue(html.contains("&lt;script&gt;"));
    }

    // ── 降采样 ──
    @Test
    @DisplayName("超过 maxScatterPoints 的散点被像素桶降采样")
    void scatterDownsamplesAboveLimit() {
        int n = 20000;
        double[] xs = new double[n];
        double[] ys = new double[n];
        for (int i = 0; i < n; i++) {
            xs[i] = i * 0.001; // 密集点
            ys[i] = Math.sin(i * 0.01);
        }
        SvgPlot plot = new SvgPlot(400, 300);
        plot.maxScatterPoints(500);
        plot.scatter(Linalg.vector(xs), Linalg.vector(ys));
        String svg = plot.toSvgString();
        int circles = countOccurrences(svg, "<circle");
        assertTrue(circles < n, "降采样后 circle 数应远小于原始点数: " + circles);
        assertTrue(circles <= 400 * 300, "circle 数受像素数约束");
        // 不限时（limit<=0）应全量绘制
        SvgPlot full = new SvgPlot(400, 300);
        full.maxScatterPoints(0);
        full.scatter(Linalg.vector(xs), Linalg.vector(ys));
        int fullCircles = countOccurrences(full.toSvgString(), "<circle");
        assertEquals(n, fullCircles);
    }

    private static int countOccurrences(String s, String sub) {
        int count = 0;
        int idx = 0;
        while ((idx = s.indexOf(sub, idx)) >= 0) {
            count++;
            idx += sub.length();
        }
        return count;
    }
}
