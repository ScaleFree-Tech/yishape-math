package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.JointplotMarginal;
import com.yishape.lab.math.plot.LegendPositions;
import com.yishape.lab.math.plot.PairplotDiagonal;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.Plots;
import com.yishape.lab.math.plot.ThemeManager;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * 补全 {@link AllChartTypesSvgTest} 未覆盖的链式配置与图表变体。
 * 输出：{@code plot-visual-audit/svg/config/} 与 {@code plot-visual-audit/png/config/}。
 */
class SvgPlotConfigCoverageTest {

    private static final String SUB = "config";

    @BeforeAll
    static void setUp() {
        PlotVisualAuditSupport.ensureDir(PlotVisualAuditSupport.SVG_ROOT + "/" + SUB);
        PlotVisualAuditSupport.ensureDir(PlotVisualAuditSupport.PNG_ROOT + "/" + SUB);
    }

    private static IVector<Double> sampleX() {
        return Linalg.linspace(0.0, 10.0, 40);
    }

    private static IVector<Double> sampleY() {
        double[] y = new double[40];
        IVector<Double> x = sampleX();
        for (int i = 0; i < 40; i++) {
            y[i] = Math.sin(x.get(i)) * 8 + 20;
        }
        return IVector.of(y);
    }

    @Test
    void allBuiltinThemesOnLineChart() throws Exception {
        IVector<Double> x = sampleX();
        IVector<Double> y = sampleY();
        for (String theme : ThemeManager.getBuiltinThemeNames()) {
            PlotVisualAuditSupport.exportAndAssert(
                Plots.ofSvg(640, 420, theme).line(x, y).title("Theme: " + theme),
                SUB, "theme_" + theme);
        }
    }

    @Test
    void allLegendPositionsOnMultiSeriesLine() throws Exception {
        IVector<Double> x = sampleX();
        double[] y1 = new double[40];
        double[] y2 = new double[40];
        for (int i = 0; i < 40; i++) {
            double xi = x.get(i);
            y1[i] = Math.sin(xi) * 6 + 22;
            y2[i] = Math.cos(xi) * 6 + 22;
        }
        List<String> pos = List.of(
            LegendPositions.TOP_RIGHT, LegendPositions.TOP_LEFT,
            LegendPositions.BOTTOM_RIGHT, LegendPositions.BOTTOM_LEFT,
            LegendPositions.RIGHT, LegendPositions.LEFT,
            LegendPositions.TOP, LegendPositions.BOTTOM, LegendPositions.BEST
        );
        for (String p : pos) {
            String slug = p.replace('-', '_');
            PlotVisualAuditSupport.exportAndAssert(
                Plots.ofSvg(700, 450)
                    .line(x, IVector.of(y1))
                    .line(x, IVector.of(y2))
                    .title("Legend " + p)
                    .legend(p),
                SUB, "legend_" + slug);
        }
    }

    @Test
    void titlesAxisLabelsAndSubtitle() throws Exception {
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(700, 450)
                .line(sampleX(), sampleY())
                .title("Main Title", "Subtitle text")
                .xlabel("Time (s)")
                .ylabel("Amplitude"),
            SUB, "meta_title_axes");
    }

    @Test
    void lineWithHueGroups() throws Exception {
        IVector<Double> x = sampleX();
        double[] y = new double[40];
        List<String> hue = new ArrayList<>(40);
        for (int i = 0; i < 40; i++) {
            double xi = x.get(i);
            y[i] = Math.sin(xi) * 5 + (i % 2 == 0 ? 18 : 28);
            hue.add(i % 2 == 0 ? "A" : "B");
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(700, 450).line(x, IVector.of(y), hue).title("Line + hue").legend(),
            SUB, "line_hue");
    }

    @Test
    void scatterWithHueGroups() throws Exception {
        IVector<Double> x = sampleX();
        double[] y = new double[40];
        List<String> hue = new ArrayList<>(40);
        for (int i = 0; i < 40; i++) {
            y[i] = x.get(i) * 0.7 + (i % 3);
            hue.add(switch (i % 3) { case 0 -> "X"; case 1 -> "Y"; default -> "Z"; });
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(700, 450).scatter(x, IVector.of(y), hue).title("Scatter + hue").legend(),
            SUB, "scatter_hue");
    }

    @Test
    void pieWithLabels() throws Exception {
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(640, 480)
                .pie(Linalg.vector(new double[]{35, 25, 20, 12, 8}),
                    List.of("A", "B", "C", "D", "E"), "")
                .title("Pie + labels"),
            SUB, "pie_labels");
    }

    @Test
    void heatmapWithAxisLabels() throws Exception {
        double[][] md = {
            {1, 2, 3, 4},
            {5, 6, 7, 8},
            {9, 10, 11, 12}
        };
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(720, 480)
                .heatmap(Linalg.matrix(md),
                    List.of("Q1", "Q2", "Q3", "Q4"),
                    List.of("R1", "R2", "R3"))
                .title("Heatmap + labels"),
            SUB, "heatmap_labels");
    }

    @Test
    void multiGroupBoxplotAndViolin() throws Exception {
        IVector<Double> g1 = Linalg.randn(60, 10.0, 2.0);
        IVector<Double> g2 = Linalg.randn(60, 20.0, 3.0);
        IVector<Double> g3 = Linalg.randn(60, 15.0, 2.5);
        double[] merged = new double[180];
        List<String> labels = new ArrayList<>(180);
        int k = 0;
        for (int i = 0; i < g1.length(); i++, k++) {
            merged[k] = g1.get(i);
            labels.add("G1");
        }
        for (int i = 0; i < g2.length(); i++, k++) {
            merged[k] = g2.get(i);
            labels.add("G2");
        }
        for (int i = 0; i < g3.length(); i++, k++) {
            merged[k] = g3.get(i);
            labels.add("G3");
        }
        IVector<Double> all = IVector.of(merged);

        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(720, 450).boxplot(all, labels).title("Boxplot groups").legend(false),
            SUB, "boxplot_groups");
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(720, 450).violinplot(all, labels).title("Violin groups").legend(false),
            SUB, "violin_groups");
    }

    @Test
    void histogramWithFittingLine() throws Exception {
        double[] data = new double[120];
        for (int i = 0; i < data.length; i++) {
            data[i] = 10 + Math.random() * 8 + (Math.random() < 0.08 ? 25 : 0);
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(720, 450).hist(Linalg.vector(data), true, new com.yishape.lab.math.plot.PlotStyle(), 18).title("Hist + KDE fit"),
            SUB, "hist_fitting");
    }

    @Test
    void barWithCategoryLabelsAndStackedMatrix() throws Exception {
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(700, 450)
                .bar(List.of("Mon", "Tue", "Wed", "Thu"), Linalg.vector(new double[]{12, 19, 8, 15}))
                .title("Bar + xticks"),
            SUB, "bar_xticks");

        IMatrix layers = Linalg.matrix(new double[][]{
            {10, 12, 8, 14},
            {6, 8, 5, 9},
            {4, 5, 3, 6}
        });
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(700, 450)
                .barStacked(List.of("Q1", "Q2", "Q3", "Q4"), layers, List.of("A", "B", "C"))
                .title("Stacked bar matrix"),
            SUB, "bar_stacked_matrix");
    }

    @Test
    void lineWithSecondaryYAxis() throws Exception {
        IVector<Double> x = sampleX();
        double[] left = new double[40];
        double[] right = new double[40];
        for (int i = 0; i < 40; i++) {
            left[i] = Math.sin(x.get(i)) * 10 + 30;
            right[i] = x.get(i) * 3 + 5;
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(760, 460)
                .lineWithSecondaryY(x, IVector.of(left), IVector.of(right))
                .y2label("Secondary")
                .ylabel("Primary")
                .title("Dual Y axis")
                .legend(),
            SUB, "line_secondary_y");
    }

    @Test
    void regplotWithAndWithoutConfidenceBand() throws Exception {
        IVector<Double> x = sampleX();
        double[] y = new double[40];
        for (int i = 0; i < 40; i++) {
            y[i] = 1.8 * x.get(i) + 2 + Linalg.randn(1, 0, 1.5).get(0);
        }
        IVector<Double> yv = IVector.of(y);
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(640, 420).regplot(x, yv, true).title("Regplot + CI"),
            SUB, "regplot_ci");
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(640, 420).regplot(x, yv, false).title("Regplot no CI"),
            SUB, "regplot_no_ci");
    }

    @Test
    void pairplotDiagonalVariants() throws Exception {
        IMatrix data = randomMatrix(40, 3);
        List<String> cols = List.of("x1", "x2", "x3");
        for (PairplotDiagonal d : PairplotDiagonal.values()) {
            PlotVisualAuditSupport.exportAndAssert(
                Plots.ofSvg(720, 680).pairplot(data, cols, d).title("Pairplot " + d),
                SUB, "pairplot_" + d.name().toLowerCase());
        }
    }

    @Test
    void jointplotMarginalVariants() throws Exception {
        IVector<Double> x = sampleX();
        double[] y = new double[40];
        for (int i = 0; i < 40; i++) {
            y[i] = 0.6 * x.get(i) + Linalg.randn(1, 0, 1.2).get(0);
        }
        for (JointplotMarginal m : JointplotMarginal.values()) {
            PlotVisualAuditSupport.exportAndAssert(
                Plots.ofSvg(620, 620).jointplot(x, IVector.of(y), m).title("Jointplot " + m),
                SUB, "jointplot_" + m.name().toLowerCase());
        }
    }

    @Test
    void candlestickWithDateLabels() throws Exception {
        int n = 18;
        double[][] ohlc = new double[n][4];
        double price = 100;
        List<String> dates = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            dates.add("2024-01-" + String.format("%02d", i + 1));
            double o = price;
            price += (Math.random() - 0.48) * 4;
            double c = price;
            ohlc[i][0] = o;
            ohlc[i][1] = c;
            ohlc[i][2] = Math.min(o, c) - 1.5;
            ohlc[i][3] = Math.max(o, c) + 1.5;
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(820, 460).candlestick(Linalg.matrix(ohlc), dates).title("Candlestick + dates"),
            SUB, "candlestick_dates");
    }

    @Test
    void radarSingleSeriesAndLogScaleApi() throws Exception {
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(640, 520)
                .radar(Linalg.vector(new double[]{4, 3.5, 4.2, 3.8, 4.5}),
                    List.of("A", "B", "C", "D", "E"))
                .title("Radar single"),
            SUB, "radar_single");

        // xscale/yscale 在 SvgPlot 中为 API 占位；仍导出以锁定行为不崩溃
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(640, 420)
                .xscale(PlotAxisScale.LOG)
                .yscale(PlotAxisScale.LOG)
                .line(logSampleX(), logSampleY())
                .title("Log-log line"),
            SUB, "log_scale_api");
    }


    private static IVector<Double> logSampleX() {
        double[] lx = new double[30];
        for (int i = 0; i < 30; i++) {
            lx[i] = Math.pow(10, i * 0.15 + 0.5);
        }
        return Linalg.vector(lx);
    }

    private static IVector<Double> logSampleY() {
        double[] ly = new double[30];
        for (int i = 0; i < 30; i++) {
            double x = Math.pow(10, i * 0.15 + 0.5);
            ly[i] = x * x * 0.01 + 1;
        }
        return Linalg.vector(ly);
    }

    private static IMatrix randomMatrix(int rows, int cols) {
        double[][] md = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                md[i][j] = Math.random() * 40 + j * 5;
            }
        }
        return Linalg.matrix(md);
    }
}
