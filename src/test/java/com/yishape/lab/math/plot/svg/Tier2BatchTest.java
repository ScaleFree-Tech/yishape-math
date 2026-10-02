package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.JointplotMarginal;
import com.yishape.lab.math.plot.PairplotDiagonal;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** Tier2 批量：facet_grid / pairplot hue / jointplot reg / errorbar / ecdf / log 策略。 */
class Tier2BatchTest {

    @Test
    @DisplayName("T5: facetGrid sharex 标志生效且两格子都有数据")
    void facetGridShareX() {
        SvgPlot plot = new SvgPlot(600, 400);
        plot.facetGrid(1, 2, true, false);
        plot.subplot(0, 0).line(Linalg.vector(new double[]{0, 10}), Linalg.vector(new double[]{1, 2}));
        plot.subplot(0, 1).line(Linalg.vector(new double[]{0, 100}), Linalg.vector(new double[]{2, 1}));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("<path"));
        assertFalse(svg.contains("NaN"));
        assertTrue(plot.getChartConfig().facetShareX);
        assertFalse(plot.getChartConfig().facetShareY);
        var holder = plot.mutableSeriesListForFigureUi().get(0);
        @SuppressWarnings("unchecked")
        var cells = (List<com.yishape.lab.math.plot.SeriesData>) holder.extraData.get("subplotSeries");
        assertNotNull(cells);
        assertEquals(2, cells.size(), "1×2 facet 应有 2 个格子");
        assertNotNull(cells.get(0).yData());
        assertNotNull(cells.get(1).yData());
    }

    @Test
    @DisplayName("T6: pairplot hue 写入 holder 且渲染无 NaN")
    void pairplotWithHue() {
        IMatrix<Double> m = Linalg.matrix(new double[][]{
                {1, 2}, {2, 3}, {10, 11}, {11, 12}
        });
        SvgPlot plot = new SvgPlot(600, 600);
        plot.pairplot(m, List.of("a", "b"), PairplotDiagonal.HIST, List.of("g1", "g1", "g2", "g2"));
        var holder = plot.mutableSeriesListForFigureUi().get(0);
        assertNotNull(holder.extraData.get("pairplotHue"), "holder 应含 pairplotHue");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        assertTrue(svg.contains("<rect") || svg.contains("<circle") || svg.contains("<path"));
    }

    @Test
    @DisplayName("T6: jointplot kind=reg 含拟合线且无 NaN")
    void jointplotKindReg() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.jointplot(Linalg.vector(new double[]{1, 2, 3, 4, 5}),
                Linalg.vector(new double[]{2, 4, 5, 4, 6}),
                JointplotMarginal.HIST, "reg");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        var extra = plot.mutableSeriesListForFigureUi().get(0).extraData;
        assertNotNull(extra.get("regSlope"));
    }

    @Test
    @DisplayName("T7: 非对称误差棒 extraData 含 yerrLo")
    void asymmetricErrorbar() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.errorbar(Linalg.vector(new double[]{1, 2, 3}),
                Linalg.vector(new double[]{2, 2, 2}),
                Linalg.vector(new double[]{1, 1, 1}),
                Linalg.vector(new double[]{0.5, 0.5, 0.5}));
        var s = plot.mutableSeriesListForFigureUi().get(0);
        assertNotNull(s.extraData.get("yerrLo"));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("<line"));
        assertFalse(svg.contains("NaN"));
    }

    @Test
    @DisplayName("T7: ecdfplot 生成阶梯 path")
    void ecdfplotRenders() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.ecdfplot(Linalg.vector(new double[]{1, 2, 2, 3, 5}));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("<path"));
        assertFalse(svg.contains("NaN"));
        var s = plot.mutableSeriesListForFigureUi().get(0);
        assertEquals("step", s.type);
        assertArrayEquals(new double[]{0.2, 0.4, 0.6, 0.8, 1.0}, s.yData(), 1e-12);
    }

    @Test
    @DisplayName("T8: log 轴丢弃非正 Y 点且标注")
    void logAxisDropsNonPositive() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{1, 2, 3, 4, 5}),
                Linalg.vector(new double[]{1, 0, -1, 4, 5}));
        plot.yscale(PlotAxisScale.LOG);
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        assertTrue(svg.contains("Dropped") || svg.contains("丢弃"),
                "log 轴应标注丢弃点数");
    }
}
