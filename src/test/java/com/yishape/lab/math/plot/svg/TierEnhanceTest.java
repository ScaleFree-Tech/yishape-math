package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.JointplotMarginal;
import com.yishape.lab.math.plot.PairplotDiagonal;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/** 提升项：pairplot 对角 KDE hue 分色、jointplot reg 置信带。 */
class TierEnhanceTest {

    @Test
    @DisplayName("pairplot 对角含 seaborn 式 hue 分组直方图（hueHistCounts）")
    void pairplotDiagonalHueHistograms() {
        IMatrix<Double> m = Linalg.matrix(new double[][]{
                {1, 10}, {2, 11}, {3, 12},
                {8, 20}, {9, 21}, {10, 22}
        });
        SvgPlot plot = new SvgPlot(600, 600);
        plot.pairplot(m, List.of("a", "b"), PairplotDiagonal.HIST,
                List.of("g1", "g1", "g1", "g2", "g2", "g2"));
        var holder = plot.mutableSeriesListForFigureUi().get(0);
        @SuppressWarnings("unchecked")
        List<com.yishape.lab.math.plot.SeriesData> cells =
                (List<com.yishape.lab.math.plot.SeriesData>) holder.extraData.get("subplotSeries");
        assertNotNull(cells);
        boolean foundHueHists = false;
        for (var cell : cells) {
            if (cell != null && cell.extraData != null
                    && cell.extraData.get("hueHistCounts") instanceof List<?> lc && lc.size() >= 2) {
                foundHueHists = true;
                break;
            }
        }
        assertTrue(foundHueHists, "对角应含 hueHistCounts（≥2 组）");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        // LOOP7：hue 叠加柱特征是 opacity=0.35（底色 hist 为 0.6）——必须断言叠加层真的画了
        int hueBars = 0;
        int idx = 0;
        while ((idx = svg.indexOf("opacity=\"0.35\"", idx)) >= 0) {
            hueBars++;
            idx += 10;
        }
        assertTrue(hueBars >= 4, "HIST 对角 hue 分组直方图应绘制半透明叠加柱(≥4), got " + hueBars);
    }

    @Test
    @DisplayName("jointplot reg 含置信带数据与 SVG path")
    void jointplotRegConfidenceBand() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.jointplot(Linalg.vector(new double[]{1, 2, 3, 4, 5, 6}),
                Linalg.vector(new double[]{2, 4, 5, 4, 6, 7}),
                JointplotMarginal.HIST, "reg");
        var holder = plot.mutableSeriesListForFigureUi().get(0);
        assertTrue(holder.extraData.get("regBandX") instanceof double[]);
        assertTrue(holder.extraData.get("regBandLo") instanceof double[]);
        assertTrue(holder.extraData.get("regBandHi") instanceof double[]);
        double[] lo = (double[]) holder.extraData.get("regBandLo");
        double[] hi = (double[]) holder.extraData.get("regBandHi");
        assertEquals(lo.length, hi.length);
        for (int i = 0; i < lo.length; i++) {
            assertTrue(hi[i] >= lo[i] - 1e-9, "置信带上界应 ≥ 下界");
        }
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        // 置信带以 opacity 0.2 多边形出现
        assertTrue(svg.contains("opacity=\"0.2\"") || svg.contains("opacity='0.2'")
                        || svg.contains("opacity=\"0.20\""),
                "应绘制置信带多边形");
    }
}
