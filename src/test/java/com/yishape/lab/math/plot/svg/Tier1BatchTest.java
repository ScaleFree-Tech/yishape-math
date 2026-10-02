package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/** Tier1 批量：heatmap 降采样 + 交互 HTML。 */
class Tier1BatchTest {

    @Test
    @DisplayName("T3: 大 heatmap 聚合后 rect 数受限")
    void largeHeatmapAggregatesCells() {
        int n = 800;
        double[][] m = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                m[i][j] = i + j;
        SvgPlot plot = new SvgPlot(400, 300);
        plot.heatmap(Linalg.matrix(m));
        String svg = plot.toSvgString();
        int rects = 0;
        int idx = 0;
        while ((idx = svg.indexOf("<rect", idx)) >= 0) { rects++; idx += 5; }
        // 256*256=65536 格 + 色条/边框等少量 rect
        assertTrue(rects <= 256 * 256 + 200, "rect 数应受 maxHeatmapCells 约束, got " + rects);
        assertFalse(svg.contains("NaN"));
    }

    @Test
    @DisplayName("T3: HeatmapRaster 均值聚合正确")
    void heatmapRasterAggregatesCorrectly() {
        double[][] m = {{1, 2}, {3, 4}};
        double[][] r = HeatmapRaster.aggregate(m, 1, 1);
        assertEquals(1, r.length);
        assertEquals(1, r[0].length);
        assertEquals(2.5, r[0][0], 1e-9);
    }

    @Test
    @DisplayName("T4: 默认 HTML 仍严格 CSP，无 JS")
    void defaultHtmlStillStrictCsp() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}));
        String html = plot.toHtml();
        assertTrue(html.contains("default-src 'none'"));
        assertFalse(html.contains("addEventListener"));
        assertFalse(html.contains("<script"));
        assertTrue(html.contains("<svg"), "应内联 SVG");
    }

    @Test
    @DisplayName("T4: 交互 HTML 含 handler 与 data 属性")
    void interactiveHtmlContainsHandlers() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.interactiveHtml(true);
        plot.scatter(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}));
        String html = plot.toHtml();
        assertTrue(html.contains("data-x="));
        assertTrue(html.contains("addEventListener"));
        assertTrue(html.contains("script-src 'unsafe-inline'"));
        assertTrue(html.contains("yishape-tip") || html.contains("tooltip") || html.contains("tip"));
    }
}
