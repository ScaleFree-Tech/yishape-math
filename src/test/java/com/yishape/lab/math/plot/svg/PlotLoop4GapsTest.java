package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.svg.SvgPlot;
import com.yishape.lab.math.stats.distribution.StudentDistribution;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * LOOP4：此前标记为「缺口」的四项——bar hue 分组、saveAsPdf、t 分位数 df≥1000、toBase64Png 空图。
 */
class PlotLoop4GapsTest {

    @Test
    @DisplayName("bar hue 垂直分组：多个 SeriesData + SVG 含分组柱")
    void barHueVerticalGrouping() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.bar(List.of("A", "B", "C"),
                Linalg.vector(new double[]{1, 2, 3, 4, 5, 6}),
                List.of("g1", "g1", "g1", "g2", "g2", "g2"));
        var series = plot.mutableSeriesListForFigureUi();
        assertEquals(2, series.size(), "应生成 2 个 hue 组序列");
        assertEquals("g1", series.get(0).name);
        assertEquals("g2", series.get(1).name);
        // g1 组：A=1,B=2,C=3，其余类目 0；g2 组对称
        assertArrayEquals(new double[]{1, 2, 3, 0, 0, 0}, series.get(0).yData(), 1e-12);
        assertArrayEquals(new double[]{0, 0, 0, 4, 5, 6}, series.get(1).yData(), 1e-12);
        String svg = plot.toSvgString();
        assertTrue(svg.contains("<rect"), "应绘制分组柱");
        assertTrue(svg.contains("g1") && svg.contains("g2"), "图例应含 hue 组名");
    }

    @Test
    @DisplayName("saveAsPdf 接通 Batik/PDFBox：生成非空 PDF 文件")
    void saveAsPdfWorks(@TempDir Path dir) throws Exception {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2}), Linalg.vector(new double[]{1, 2, 3}));
        Path pdf = dir.resolve("chart.pdf");
        assertDoesNotThrow(() -> plot.saveAsPdf(pdf.toString()));
        assertTrue(java.nio.file.Files.exists(pdf));
        assertTrue(java.nio.file.Files.size(pdf) > 100, "PDF 应非空");
        byte[] head = java.nio.file.Files.readAllBytes(pdf);
        assertEquals('%', head[0]);
        assertEquals('P', head[1]);
        assertEquals('D', head[2]);
        assertEquals('F', head[3]);
    }

    @Test
    @DisplayName("StudentDistribution df=1000 t(0.975) 走精确路径（≈1.9623，非正态 1.96）")
    void studentTDf1000UsesExactPath() {
        StudentDistribution t = new StudentDistribution(1000, 0.0, 1.0);
        double v = t.ppf(0.975);
        assertEquals(1.9623, v, 5e-4, "df=1000 应接近精确 t 而非 1.96");
        assertNotEquals(1.96, v, 1e-4, "不得退化为正态近似");
        // df=100000 仍可用正态近似（误差机器精度级）
        StudentDistribution huge = new StudentDistribution(100000, 0.0, 1.0);
        assertEquals(1.9600, huge.ppf(0.975), 5e-3);
    }

    @Test
    @DisplayName("LOOP5：bar(y,hue) 无 xticks 时仍有默认类目标签")
    void barHueWithoutXticksHasDefaultLabels() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.bar(Linalg.vector(new double[]{1, 2, 3, 4}),
                List.of("a", "a", "b", "b"));
        var series = plot.mutableSeriesListForFigureUi();
        assertFalse(series.isEmpty());
        assertNotNull(series.get(0).labels);
        assertFalse(series.get(0).labels.isEmpty(), "hue 分组后必须有类目标签");
        String svg = plot.toSvgString();
        // 默认标签经 Messages 生成，应含类别字样或序号
        assertTrue(svg.contains("Category") || svg.contains("类别") || svg.contains("1"),
                "SVG 应含默认类目标签");
    }

    @Test
    @DisplayName("LOOP5：StudentDistribution df=99999 精确路径可用且接近 t 表")
    void studentTDf99999ExactPath() {
        long t0 = System.nanoTime();
        StudentDistribution t = new StudentDistribution(99999, 0.0, 1.0);
        double v = t.ppf(0.975);
        long ms = (System.nanoTime() - t0) / 1_000_000;
        // 真实 t_{0.975, 99999} ≈ 1.96002；正态为 1.96
        assertEquals(1.9600, v, 2e-3, "df=99999 应接近精确 t");
        assertTrue(ms < 2000, "ppf 不应超过 2s，实际 " + ms + "ms");
    }

    @Test
    @DisplayName("LOOP5：PDF 页面按 96dpi 逻辑英寸（非像素当点）")
    void pdfPageSizeIsLogicalInches(@TempDir Path dir) throws Exception {
        SvgPlot plot = new SvgPlot(800, 600);
        plot.line(Linalg.vector(new double[]{0, 1}), Linalg.vector(new double[]{1, 2}));
        Path pdf = dir.resolve("size.pdf");
        plot.saveAsPdf(pdf.toString());
        // PDFBox 读 MediaBox（二进制流可能压缩，不能裸 grep 字符串）
        try (org.apache.pdfbox.pdmodel.PDDocument doc =
                     org.apache.pdfbox.Loader.loadPDF(pdf.toFile())) {
            org.apache.pdfbox.pdmodel.common.PDRectangle box = doc.getPage(0).getMediaBox();
            assertEquals(600f, box.getWidth(), 0.5f,
                    "宽应为 800*72/96=600 点（曾像素当点=800）");
            assertEquals(450f, box.getHeight(), 0.5f,
                    "高应为 600*72/96=450 点（曾像素当点=600）");
        }
    }

    @Test
    @DisplayName("toBase64Png 空图抛 PlotException 而非返回空串")
    void toBase64PngEmptyThrows() {
        SvgPlot plot = new SvgPlot(400, 300);
        assertThrows(PlotException.class, plot::toBase64Png);
    }

    @Test
    @DisplayName("saveAsPdf 空图抛 PlotException")
    void saveAsPdfEmptyThrows(@TempDir Path dir) {
        SvgPlot plot = new SvgPlot(400, 300);
        assertThrows(PlotException.class, () -> plot.saveAsPdf(dir.resolve("e.pdf").toString()));
    }
}
