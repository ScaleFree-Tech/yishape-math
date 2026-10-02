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
    @DisplayName("pairplot 对角 KDE 含 hue 分色曲线")
    void pairplotDiagonalKdeHueCurves() {
        IMatrix<Double> m = Linalg.matrix(new double[][]{
                {1, 10}, {2, 11}, {3, 12},
                {8, 20}, {9, 21}, {10, 22}
        });
        SvgPlot plot = new SvgPlot(600, 600);
        plot.pairplot(m, List.of("a", "b"), PairplotDiagonal.KDE,
                List.of("g1", "g1", "g1", "g2", "g2", "g2"));
        var holder = plot.mutableSeriesListForFigureUi().get(0);
        @SuppressWarnings("unchecked")
        List<com.yishape.lab.math.plot.SeriesData> cells =
                (List<com.yishape.lab.math.plot.SeriesData>) holder.extraData.get("subplotSeries");
        assertNotNull(cells);
        boolean foundHueCurves = false;
        for (var cell : cells) {
            if (cell.extraData != null && cell.extraData.get("hueCurves") instanceof List<?> lc
                    && !lc.isEmpty()) {
                foundHueCurves = true;
                break;
            }
        }
        assertTrue(foundHueCurves, "对角 KDE 格子应含 hueCurves");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        // 对角 KDE 应输出多条不同 stroke 色的 path（hue 分色进入渲染结果）
        int coloredPaths = 0;
        java.util.Set<String> strokes = new java.util.HashSet<>();
        int idx = 0;
        while ((idx = svg.indexOf("stroke=\"#", idx)) >= 0) {
            int end = svg.indexOf('"', idx + 8);
            if (end > idx) {
                strokes.add(svg.substring(idx + 8, Math.min(end, idx + 15)));
                idx = end;
            } else {
                break;
            }
        }
        coloredPaths = strokes.size();
        assertTrue(coloredPaths >= 2, "对角 hue 分色应出现 ≥2 种 stroke 色, got " + strokes);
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
