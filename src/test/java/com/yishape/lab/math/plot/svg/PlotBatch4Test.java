package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.ChartType;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * 第四批：ChartType 统一 / pairplot 列复用 / SeriesData double[] 缓存 / 非笛卡尔多序列策略。
 */
class PlotBatch4Test {

    @Test
    @DisplayName("ChartType key 单轨：fromKey 与渲染器 map key 一致")
    void chartTypeKeysUnified() {
        assertEquals("line", ChartType.LINE.key());
        assertEquals("histogram", ChartType.HIST.key());
        assertEquals("histogram", ChartType.HISTOGRAM.key()); // 别名同 key
        assertEquals("violin", ChartType.VIOLIN.key());
        assertEquals("theme_river", ChartType.THEME_RIVER.key());
        assertEquals(ChartType.AREA, ChartType.fromKey("area"));
        assertEquals(ChartType.BUBBLE, ChartType.fromKey("bubble"));
        assertEquals(ChartType.CI_BAND, ChartType.fromKey("ci_band"));
        assertEquals(ChartType.NONE, ChartType.fromKey("nope"));
    }

    @Test
    @DisplayName("SeriesData.xData/yData 物化缓存且可失效")
    void seriesDataCachesDoubleArray() {
        IVector<Double> x = Linalg.vector(new double[]{1, 2, 3});
        IVector<Double> y = Linalg.vector(new double[]{4, 5, 6});
        SeriesData s = new SeriesData("t", x, y, null, "line");
        double[] xd = s.xData();
        assertArrayEquals(new double[]{1, 2, 3}, xd, 1e-12);
        assertSame(xd, s.xData(), "二次访问应命中缓存");
        assertArrayEquals(new double[]{4, 5, 6}, s.yData(), 1e-12);
        s.invalidateCache();
        assertNotSame(xd, s.xData(), "invalidate 后应重新物化");
    }

    @Test
    @DisplayName("pairplot 每列只抽取一次（列引用复用）")
    void pairplotReusesColumnReferences() {
        IMatrix<Double> m = Linalg.matrix(new double[][]{
            {1, 10, 100},
            {2, 20, 200},
            {3, 30, 300},
            {4, 40, 400}
        });
        SvgPlot plot = new SvgPlot(800, 600);
        plot.pairplot(m, List.of("a", "b", "c"), com.yishape.lab.math.plot.PairplotDiagonal.HIST);
        List<SeriesData> cells = plot.mutableSeriesListForFigureUi();
        // holder 是 subplots 类型
        assertFalse(cells.isEmpty());
        SeriesData holder = cells.get(0);
        @SuppressWarnings("unchecked")
        List<SeriesData> grid = (List<SeriesData>) holder.extraData.get("subplotSeries");
        assertNotNull(grid);
        // 对角线 hist 序列的 y 与非对角 scatter 的 y 应共享同一列对象（引用相等）
        SeriesData diagA = null;
        SeriesData offBA = null; // row=1,col=0 → x=col0, y=col1
        for (SeriesData c : grid) {
            if (c.y == null) continue;
            if ("a".equals(c.name) && "histogram".equals(c.type)) diagA = c;
            if (c.name != null && c.name.contains("b vs a")) offBA = c;
        }
        assertNotNull(diagA, "对角线 a 的 histogram 序列应存在");
        assertNotNull(offBA, "b vs a 散点序列应存在");
        // pairplot 列抽取一次：offBA.y 应与 diagA.y 是同一列（列1）…… offBA 是 x=b,y=a？
        // 名称格式 names.get(j)+" vs "+names.get(i) → "b vs a" 表示 j=b(1), i=a(0) → x=col1, y=col0
        // diagA.y 是 col0；offBA.y 应是 col0 → 同一引用
        assertSame(diagA.y, offBA.y,
                "pairplot 列应复用同一 IVector（O(p·n) 而非 O(p²·n)）");
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
    }

    @Test
    @DisplayName("非笛卡尔单内容图：第二次调用替换而非叠画")
    void singleContentChartReplacesOnSecondCall() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.pie(Linalg.vector(new double[]{1, 2, 3}));
        plot.pie(Linalg.vector(new double[]{4, 5, 6, 7}));
        List<SeriesData> series = plot.mutableSeriesListForFigureUi();
        assertEquals(1, series.size(), "第二次 pie() 应替换首个序列而非追加");
        assertEquals(4, series.get(0).y.length());
    }

    @Test
    @DisplayName("radar 多序列共享全局 max（一次 renderMulti）")
    void radarMultiSeriesGlobalMax() {
        SvgPlot plot = new SvgPlot(500, 400);
        plot.radar(new IVector[]{
            Linalg.vector(new double[]{1, 2, 3}),
            Linalg.vector(new double[]{10, 20, 30})
        }, List.of("A", "B", "C"));
        String svg = plot.toSvgString();
        assertFalse(svg.contains("NaN"));
        assertTrue(svg.contains("<polygon"));
        // 两个序列多边形都应存在（按 stroke 颜色数粗查：至少 2 个 data polygon + 网格）
        int polygons = countOccurrences(svg, "<polygon");
        assertTrue(polygons >= 7, "网格5层 + 至少2个数据多边形, got " + polygons);
    }

    @Test
    @DisplayName("笛卡尔渲染走 double[] 缓存路径仍正确")
    void cartesianStillCorrectWithDoubleCache() {
        SvgPlot plot = new SvgPlot(400, 300);
        plot.line(Linalg.vector(new double[]{0, 1, 2, 3}),
                  Linalg.vector(new double[]{1, 4, 9, 16}));
        String svg = plot.toSvgString();
        assertTrue(svg.contains("<path"));
        assertFalse(svg.contains("NaN"));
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
