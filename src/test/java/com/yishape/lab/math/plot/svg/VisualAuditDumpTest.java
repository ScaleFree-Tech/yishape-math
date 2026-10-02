package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.JointplotMarginal;
import com.yishape.lab.math.plot.PairplotDiagonal;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.figure.SvgPlotFigureSupport;
import com.yishape.lab.math.plot.svg.SvgPlot;
import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.List;

/** 生成目检用 PNG（visual-audit，不入 CI golden）。 */
class VisualAuditDumpTest {

    private void dump(String name, IPlot plot) throws Exception {
        Path dir = Path.of("target/plot-visual-audit");
        java.nio.file.Files.createDirectories(dir);
        SvgPlotFigureSupport.exportPng((SvgPlot) plot, dir.resolve(name + ".png").toFile());
    }

    @Test
    void dumpAll() throws Exception {
        dump("01_line", new SvgPlot(480, 320)
                .line(Linalg.vector(new double[]{0, 1, 2, 3, 4, 5}),
                      Linalg.vector(new double[]{1, 3, 2, 5, 4, 6}))
                .title("Line").xlabel("x").ylabel("y"));

        dump("02_scatter", new SvgPlot(480, 320)
                .scatter(Linalg.vector(new double[]{1, 2, 3, 4, 5}),
                         Linalg.vector(new double[]{2, 4, 3, 6, 5}))
                .title("Scatter"));

        dump("03_bar_xticks", new SvgPlot(480, 320)
                .bar(List.of("A", "B", "C"), Linalg.vector(new double[]{3, 5, 2}))
                .title("Bar with xticks"));

        dump("04_boxplot", new SvgPlot(480, 320)
                .boxplot(Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20}))
                .title("Boxplot"));

        dump("05_pie", new SvgPlot(480, 320)
                .pie(Linalg.vector(new double[]{30, 20, 50}))
                .title("Pie"));

        dump("06_histogram", new SvgPlot(480, 320)
                .hist(Linalg.vector(new double[]{1, 2, 2, 3, 3, 3, 4, 4, 5, 8}), true)
                .title("Histogram"));

        dump("07_log_axis", new SvgPlot(480, 320)
                .line(Linalg.vector(new double[]{1, 2, 3, 4, 5}),
                      Linalg.vector(new double[]{1, 10, 100, 1000, 10000}))
                .yscale(PlotAxisScale.LOG).title("Log Y axis"));

        dump("08_time_axis", new SvgPlot(480, 320)
                .line(Linalg.vector(new double[]{1704067200000.0, 1704153600000.0, 1704240000000.0}),
                      Linalg.vector(new double[]{1, 2, 1.5}))
                .xscale(PlotAxisScale.TIME).title("TIME axis"));

        dump("09_ecdf", new SvgPlot(480, 320)
                .ecdfplot(Linalg.vector(new double[]{1, 2, 2, 3, 3, 3, 4, 5, 7, 9}))
                .title("ECDF"));

        dump("10_candlestick", new SvgPlot(480, 320)
                .candlestick(Linalg.matrix(new double[][]{
                        {10, 12, 9, 13}, {12, 11, 10, 14}, {11, 15, 11, 16},
                        {15, 14, 12, 17}, {14, 18, 13, 19}
                }), List.of("D1", "D2", "D3", "D4", "D5"))
                .title("Candlestick"));

        dump("11_gauge", new SvgPlot(480, 320).gauge(80, 100, 0));

        dump("12_facet_grid", new SvgPlot(600, 400).facetGrid(1, 2, true, false)
                .subplot(0, 0).line(Linalg.vector(new double[]{0, 10}), Linalg.vector(new double[]{1, 2}))
                .subplot(0, 1).line(Linalg.vector(new double[]{0, 100}), Linalg.vector(new double[]{2, 1}))
                .title("facetGrid sharex"));

        dump("13_jointplot_reg", new SvgPlot(500, 400)
                .jointplot(Linalg.vector(new double[]{1, 2, 3, 4, 5, 6, 7, 8}),
                           Linalg.vector(new double[]{2, 3, 5, 4, 6, 7, 8, 9}),
                           JointplotMarginal.HIST, "reg"));

        dump("14_pairplot_hue", new SvgPlot(600, 600)
                .pairplot(Linalg.matrix(new double[][]{
                        {1, 10}, {2, 11}, {3, 12}, {8, 20}, {9, 21}, {10, 22}
                }), List.of("a", "b"), PairplotDiagonal.HIST,
                        List.of("g1", "g1", "g1", "g2", "g2", "g2")));

        dump("15_heatmap", new SvgPlot(480, 320)
                .heatmap(Linalg.matrix(new double[][]{
                        {1, 2, 3}, {4, 5, 6}, {7, 8, 10}
                })).title("Heatmap"));

        double[][] big = new double[400][400];
        for (int i = 0; i < 400; i++)
            for (int j = 0; j < 400; j++)
                big[i][j] = Math.sin(i * 0.05) * Math.cos(j * 0.05) * 50 + 50;
        dump("16_heatmap_400", new SvgPlot(480, 320).heatmap(Linalg.matrix(big)).title("Heatmap 400"));

        double[] xs = new double[5000];
        double[] ys = new double[5000];
        for (int i = 0; i < 5000; i++) { xs[i] = i * 0.01; ys[i] = Math.sin(i * 0.001); }
        dump("17_scatter_ds", new SvgPlot(480, 320).maxScatterPoints(200)
                .scatter(Linalg.vector(xs), Linalg.vector(ys)).title("Scatter ds 5k"));

        dump("18_violin", new SvgPlot(480, 320)
                .violinplot(Linalg.vector(new double[]{2, 3, 3, 4, 4, 4, 5, 5, 6, 8, 9}))
                .title("Violin"));

        dump("19_bar_hue", new SvgPlot(480, 320)
                .bar(Linalg.vector(new double[]{1, 2, 3, 4}), List.of("g1", "g1", "g2", "g2"))
                .title("Bar hue"));

        dump("20_regplot", new SvgPlot(480, 320)
                .regplot(Linalg.vector(new double[]{1, 2, 3, 4, 5, 6}),
                         Linalg.vector(new double[]{2, 4, 5, 4, 6, 7}), true)
                .title("Regplot CI"));
    }
}
