package com.yishape.lab.math.plot.svg;

import com.yishape.lab.math.plot.svg.renderers.SvgPolarRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgPieRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgCartesianRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgGaugeRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgHeatmapRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgQqplotRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgSunburstRenderer;
import com.yishape.lab.math.plot.svg.renderers.AbstractSvgChartRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgHistogramRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgBarRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgViolinRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgSubplotsRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgJointplotRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgBoxplotRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgRadarRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgPairplotRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgTreemapRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgFunnelRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgSankeyRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgParallelRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgTreeRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgRegplotRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgThemeRiverRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgGraphRenderer;
import com.yishape.lab.math.plot.svg.renderers.SvgCandlestickRenderer;
import com.yishape.lab.math.linalg.IMatrix;
import com.yishape.lab.math.linalg.IVector;
import com.yishape.lab.math.linalg.Linalg;
import com.yishape.lab.math.plot.PlotAxisScale;
import com.yishape.lab.math.plot.PlotStats;
import com.yishape.lab.math.plot.IPlot;
import com.yishape.lab.math.plot.PlotException;
import com.yishape.lab.math.plot.PlotHostBridge;
import com.yishape.lab.math.plot.figure.SvgPlotFigureSupport;
import com.yishape.lab.math.plot.swing.SvgPlotFigureWindow;
import com.yishape.lab.math.plot.ChartConfig;
import com.yishape.lab.math.plot.ThemeManager;
import com.yishape.lab.math.plot.SeriesData;
import com.yishape.lab.math.plot.ChartType;
import com.yishape.lab.math.plot.PlotStyle;
import com.yishape.lab.math.plot.PlotKde;
import com.yishape.lab.math.plot.PairplotDiagonal;
import com.yishape.lab.math.plot.JointplotMarginal;
import com.yishape.lab.math.plot.LegendPositions;
import com.yishape.lab.util.Messages;

import java.awt.Desktop;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.Base64;

/**
 * 真正的矢量SVG图表实现。
 * 支持箱线图、直方图等，SVG元素（&lt;rect&gt;、&lt;line&gt;、&lt;text&gt;）绘制，放大无模糊。
 *
 * <p>实现 IPlot 接口，使用方式：
 * <pre>{@code
 * IPlot plot = Plots.ofSvg(800, 600);
 * plot.boxplot(Linalg.vector(data)).title("箱线图");
 * plot.saveAsSvg("out.svg");
 * }</pre>
 */
public class SvgPlot implements IPlot {

    private static final com.yishape.lab.util.YishapeLogger log =
            com.yishape.lab.util.YishapeLogger.getLogger(SvgPlot.class);

    private ChartType currentChartType = ChartType.LINE;
    private final List<SeriesData> seriesList = new ArrayList<>();
    private ChartConfig chartConfig;
    /** Legend position string (see {@link LegendPositions}). */
    private String legendPosition = LegendPositions.TOP_RIGHT;
    private String theme = "default";
    private Integer pendingBins = null;
    private Boolean pendingFittingLine = null;

    /** IPlot subplots / subplot：按格子暂存序列，在 {@link #toSvgString()} 时合成 subplots 图层 */
    private boolean facetMode;
    private int facetRows = 1, facetCols = 1;
    private int facetCursor;
    private SeriesData[] facetCells;

    /**
     * 在 {@link #finalizeFacetSubplotsIfNeeded()} 写入 subplots 持有者的 extraData：
     * {@code facetLayout}=pairplot 时附 {@code columnNames}。
     */
    private String pendingFacetLayout;
    private List<String> pendingFacetColumnNames;
    private double[] pendingPairplotColMin;
    private double[] pendingPairplotColMax;
    /** pairplot hue：写入 subplots 持有者 extraData，供散点格着色。 */
    private List<String> pendingFacetHolderHue;

    private final Map<String, AbstractSvgChartRenderer> renderers = Map.ofEntries(
        Map.entry("line", new SvgCartesianRenderer()),
        Map.entry("scatter", new SvgCartesianRenderer()),
        Map.entry("area", new SvgCartesianRenderer()),
        Map.entry("step", new SvgCartesianRenderer()),
        Map.entry("bubble", new SvgCartesianRenderer()),
        Map.entry("errorbar", new SvgCartesianRenderer()),
        Map.entry("ci_band", new SvgCartesianRenderer()),
        Map.entry("bar", new SvgBarRenderer()),
        Map.entry("pie", new SvgPieRenderer()),
        Map.entry("histogram", new SvgHistogramRenderer()),
        Map.entry("polar_bar", new SvgPolarRenderer()),
        Map.entry("polar_line", new SvgPolarRenderer()),
        Map.entry("polar_scatter", new SvgPolarRenderer()),
        Map.entry("radar", new SvgRadarRenderer()),
        Map.entry("heatmap", new SvgHeatmapRenderer()),
        Map.entry("boxplot", new SvgBoxplotRenderer()),
        Map.entry("violin", new SvgViolinRenderer()),
        Map.entry("candlestick", new SvgCandlestickRenderer()),
        Map.entry("funnel", new SvgFunnelRenderer()),
        Map.entry("sankey", new SvgSankeyRenderer()),
        Map.entry("sunburst", new SvgSunburstRenderer()),
        Map.entry("treemap", new SvgTreemapRenderer()),
        Map.entry("tree", new SvgTreeRenderer()),
        Map.entry("graph", new SvgGraphRenderer()),
        Map.entry("parallel", new SvgParallelRenderer()),
        Map.entry("theme_river", new SvgThemeRiverRenderer()),
        Map.entry("gauge", new SvgGaugeRenderer()),
        Map.entry("pairplot", new SvgPairplotRenderer()),
        Map.entry("jointplot", new SvgJointplotRenderer()),
        Map.entry("subplots", new SvgSubplotsRenderer()),
        Map.entry("qqplot", new SvgQqplotRenderer()),
        Map.entry("regplot", new SvgRegplotRenderer())
    );

    public SvgPlot() { this(800, 600); }
    public SvgPlot(int width, int height) { this(width, height, "default"); }
    public SvgPlot(int width, int height, String theme) {
        this.chartConfig = new ChartConfig(width, height);
        this.chartConfig.paddingLeft = 80;
        this.chartConfig.paddingRight = 50;
        this.chartConfig.paddingTop = 80;
        this.chartConfig.paddingBottom = 80;
        this.theme = theme;
    }

    public int getWidth() { return chartConfig.width; }
    public int getHeight() { return chartConfig.height; }
    public ChartConfig getChartConfig() { return chartConfig; }

    /**
     * 供交互式预览等场景就地编辑序列展示名；与内部 {@link #seriesList} 为同一列表。
     */
    public List<SeriesData> mutableSeriesListForFigureUi() {
        finalizeFacetSubplotsIfNeeded();
        return seriesList;
    }

    private void abandonFacet() {
        facetMode = false;
        facetCells = null;
        pendingFacetLayout = null;
        pendingFacetColumnNames = null;
        pendingPairplotColMin = null;
        pendingPairplotColMax = null;
        pendingFacetHolderHue = null;
    }

    /** 单序列：子图模式写入当前格，否则替换 {@link #seriesList} */
    private void assignPrimaryOrFacet(SeriesData s, ChartType chartType) {
        currentChartType = chartType;
        if (facetMode && facetCells != null && facetCursor >= 0 && facetCursor < facetCells.length) {
            facetCells[facetCursor] = s;
            return;
        }
        // 单内容图（pie/box/violin/…）：重复调用替换而非叠画整图（曾两次 pie() 叠在同一圆心）
        if (isSingleContentChart(s.type) && !seriesList.isEmpty()) {
            seriesList.clear();
        } else if (!seriesList.isEmpty() && !sameRendererGroup(seriesList.get(0).type, s.type)) {
            seriesList.clear();
        }
        seriesList.add(s);
    }

    /** 非笛卡尔单内容图型：多序列调用应替换而非叠加整图。 */
    private static boolean isSingleContentChart(String type) {
        if (type == null) {
            return false;
        }
        return switch (ChartType.fromKey(type)) {
            case PIE, BOXPLOT, VIOLIN, HIST, GAUGE, RADAR, QQPLOT, FUNNEL,
                 CANDLESTICK, HEATMAP, SUNBURST, TREEMAP, TREE, GRAPH, PARALLEL,
                 THEME_RIVER, SANKEY, POLAR_BAR, POLAR_LINE, POLAR_SCATTER -> true;
            default -> false;
        };
    }

    /** 同渲染器组可叠加多序列（与 JavaFx {@code addSeries} 一致，供 legend / 多线叠加）。 */
    private static boolean sameRendererGroup(String existing, String incoming) {
        return rendererGroupKey(existing).equals(rendererGroupKey(incoming));
    }

    private static String rendererGroupKey(String type) {
        if (type == null) {
            return "";
        }
        // 经 ChartType 统一（曾为散落的字符串 switch，与枚举双轨漂移）
        return switch (ChartType.fromKey(type)) {
            case LINE, SCATTER, AREA, STEP, BUBBLE, ERRORBAR, CI_BAND -> "cartesian";
            case BAR, BARH, BAR_STACKED -> "bar";
            case VIOLIN -> "violin";
            case HIST -> "histogram";
            case NONE -> type == null ? "" : type;
            default -> type;
        };
    }

    /** 将子图格子合并为 type=subplots 的单一图层，供 {@link SvgSubplotsRenderer} 渲染 */
    private void finalizeFacetSubplotsIfNeeded() {
        if (!facetMode || facetCells == null) return;
        List<SeriesData> cellList = new ArrayList<>(Arrays.asList(facetCells));
        SeriesData holder = new SeriesData("Subplots", null, null, new PlotStyle(), "subplots");
        holder.extraData.put("subplotSeries", cellList);
        holder.extraData.put("grid", new int[]{facetRows, facetCols});
        if (pendingFacetLayout != null) {
            holder.extraData.put("facetLayout", pendingFacetLayout);
            if (pendingFacetColumnNames != null) {
                holder.extraData.put("columnNames", new ArrayList<>(pendingFacetColumnNames));
            }
            if (pendingPairplotColMin != null) {
                holder.extraData.put("pairplotColMin", pendingPairplotColMin);
                holder.extraData.put("pairplotColMax", pendingPairplotColMax);
            }
            if (pendingFacetHolderHue != null) {
                holder.extraData.put("pairplotHue", pendingFacetHolderHue);
            }
        }
        pendingFacetLayout = null;
        pendingFacetColumnNames = null;
        pendingPairplotColMin = null;
        pendingPairplotColMax = null;
        pendingFacetHolderHue = null;
        seriesList.clear();
        seriesList.add(holder);
        facetMode = false;
        facetCells = null;
    }

    private static IVector<Double> matrixColumnForPairplot(IMatrix<?> m, int col) {
        int r = m.getRowNum();
        double[] buf = new double[r];
        for (int i = 0; i < r; i++) {
            buf[i] = m.get(i, col);
        }
        return Linalg.vector(buf);
    }

    private IVector<Double>[] kdeForPairplotCell(IVector<Double> col, int gridPoints, double bandwidthIn) {
        double bw = bandwidthIn <= 0 ? PlotKde.scottBandwidth(col) : bandwidthIn;
        return PlotKde.toVectors(PlotKde.evaluate(col, bw, gridPoints));
    }

    // ──────────────────────────────────────────────────────
    // 笛卡尔系：line / scatter / area / step / bubble / errorBar
    // ──────────────────────────────────────────────────────

    public SvgPlot line(IVector x, IVector y) {
        SeriesData s = new SeriesData("Line", x, (IVector<Double>) y, new PlotStyle(), "line");
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }
    public SvgPlot line(IVector x) {
        // IPlot 契约：单向量线图 = 值 vs 下标（曾误用 x 同时作两轴，画出对角线）
        int n = x.length();
        IVector<Double> idx = Linalg.linspace(0.0, Math.max(0, n - 1), n);
        SeriesData s = new SeriesData("Line", idx, (IVector<Double>) x, new PlotStyle(), "line");
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }
    public SvgPlot scatter(IVector x, IVector y) {
        SeriesData s = new SeriesData("Scatter", x, (IVector<Double>) y, new PlotStyle(), "scatter");
        assignPrimaryOrFacet(s, ChartType.SCATTER);
        return this;
    }
    public SvgPlot scatter(IVector x, IVector y, IVector sizes) {
        return bubble(x, y, sizes);
    }
    public SvgPlot area(IVector x, IVector y) {
        SeriesData s = new SeriesData("Area", x, (IVector<Double>) y, new PlotStyle(), "area");
        s.extraData.put("area", true);
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }
    public SvgPlot step(IVector x, IVector y) {
        SeriesData s = new SeriesData("Step", x, (IVector<Double>) y, new PlotStyle(), "step");
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }
    public SvgPlot bubble(IVector x, IVector y, IVector sizes) {
        SeriesData s = new SeriesData("Bubble", x, (IVector<Double>) y, new PlotStyle(), "bubble");
        s.extraData.put("sizes", sizes);
        assignPrimaryOrFacet(s, ChartType.SCATTER);
        return this;
    }
    public SvgPlot errorBar(IVector x, IVector y, IVector yErr) {
        SeriesData s = new SeriesData("ErrorBar", x, (IVector<Double>) y, new PlotStyle(), "errorbar");
        s.extraData.put("yerr", yErr);
        assignPrimaryOrFacet(s, ChartType.SCATTER);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 柱状图
    // ──────────────────────────────────────────────────────

    public SvgPlot bar(IVector y) {
        SeriesData s = new SeriesData("Bar", null, (IVector<Double>) y, new PlotStyle(), "bar");
        assignPrimaryOrFacet(s, ChartType.BAR);
        return this;
    }

    public SvgPlot groupedBar(IVector[] groups) {
        abandonFacet();
        currentChartType = ChartType.BAR;
        seriesList.clear();
        for (int i = 0; i < groups.length; i++) {
            SeriesData s = new SeriesData("Group" + i, null, (IVector<Double>) groups[i], new PlotStyle(), "bar");
            seriesList.add(s);
        }
        return this;
    }

    public SvgPlot stackedBar(IVector[] stacks) {
        abandonFacet();
        currentChartType = ChartType.BAR;
        seriesList.clear();
        for (int i = 0; i < stacks.length; i++) {
            SeriesData s = new SeriesData("Stack" + i, null, (IVector<Double>) stacks[i], new PlotStyle(), "bar");
            s.extraData.put("stacked", true);
            seriesList.add(s);
        }
        return this;
    }

    public SvgPlot horizontalBar(IVector y) {
        SeriesData s = new SeriesData("HBar", null, (IVector<Double>) y, new PlotStyle(), "bar");
        s.extraData.put("horizontal", true);
        assignPrimaryOrFacet(s, ChartType.BAR);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 置信带
    // ──────────────────────────────────────────────────────

    public SvgPlot ciBand(IVector x, IVector y, IVector yLow, IVector yHigh) {
        SeriesData s = new SeriesData("CiBand", x, (IVector<Double>) y, new PlotStyle(), "ci_band");
        s.extraData.put("yLow", yLow);
        s.extraData.put("yHigh", yHigh);
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 极坐标变体
    // ──────────────────────────────────────────────────────

    public SvgPlot polarBar(IVector theta, IVector r) {
        SeriesData s = new SeriesData("PolarBar", theta, (IVector<Double>) r, new PlotStyle(), "polar_bar");
        assignPrimaryOrFacet(s, ChartType.POLAR_BAR);
        return this;
    }

    public SvgPlot polarScatter(IVector theta, IVector r) {
        SeriesData s = new SeriesData("PolarScatter", theta, (IVector<Double>) r, new PlotStyle(), "polar_scatter");
        assignPrimaryOrFacet(s, ChartType.POLAR_SCATTER);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 饼图
    // ──────────────────────────────────────────────────────

    public SvgPlot pie(IVector data) {
        SeriesData s = new SeriesData("Pie", null, (IVector<Double>) data, new PlotStyle(), "pie");
        assignPrimaryOrFacet(s, ChartType.PIE);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 极坐标
    // ──────────────────────────────────────────────────────

    public SvgPlot polar(IVector theta, IVector r) {
        SeriesData s = new SeriesData("Polar", theta, (IVector<Double>) r, new PlotStyle(), "polar_line");
        assignPrimaryOrFacet(s, ChartType.POLAR_LINE);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 雷达图
    // ──────────────────────────────────────────────────────

    public SvgPlot radar(IVector[] values, List<String> categories) {
        abandonFacet();
        currentChartType = ChartType.RADAR;
        seriesList.clear();
        for (IVector v : values) {
            SeriesData s = new SeriesData("Radar", null, (IVector<Double>) v, new PlotStyle(), "radar");
            s.labels = new ArrayList<>(categories);
            seriesList.add(s);
        }
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 热力图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot heatmap(IMatrix matrix) {
        SeriesData s = new SeriesData("Heatmap", null, null, new PlotStyle(), "heatmap");
        s.extraData.put("matrixData", matrix);
        assignPrimaryOrFacet(s, ChartType.HEATMAP);
        return this;
    }
    @SuppressWarnings("unchecked")
    public SvgPlot heatmap(IMatrix matrix, List<String> xLabels, List<String> yLabels) {
        SeriesData s = new SeriesData("Heatmap", null, null, new PlotStyle(), "heatmap");
        s.extraData.put("matrixData", matrix);
        s.extraData.put("xLabels", xLabels);
        s.extraData.put("yLabels", yLabels);
        assignPrimaryOrFacet(s, ChartType.HEATMAP);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 箱线图
    // ──────────────────────────────────────────────────────

    public SvgPlot boxplot(IVector data) { return boxplot(data, null); }
    public SvgPlot boxplot(IVector data, List<String> labels) {
        SeriesData series = new SeriesData("Boxplot", null, (IVector<Double>) data,
            new PlotStyle(), "boxplot");
        series.labels = labels != null ? labels : new ArrayList<>();
        assignPrimaryOrFacet(series, ChartType.BOXPLOT);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 直方图
    // ──────────────────────────────────────────────────────

    public SvgPlot histogram(IVector data) {
        SeriesData series = new SeriesData("Histogram", null, (IVector<Double>) data,
            new PlotStyle(), "histogram");
        if (pendingBins != null) {
            series.extraData.put("bins", pendingBins);
            pendingBins = null;
        }
        if (pendingFittingLine != null) {
            series.extraData.put("fittingLine", pendingFittingLine);
            pendingFittingLine = null;
        }
        assignPrimaryOrFacet(series, ChartType.HIST);
        return this;
    }
    public SvgPlot histogram(IVector data, int bins) {
        pendingBins = bins;
        return histogram(data);
    }

    // ──────────────────────────────────────────────────────
    // 小提琴图
    // ──────────────────────────────────────────────────────

    public SvgPlot violinplot(IVector data) { return violinplot(data, (List<String>) null); }
    public SvgPlot violinplot(IVector data, List<String> labels) {
        SeriesData series = new SeriesData("Violin", null, (IVector<Double>) data,
            new PlotStyle(), "violin");
        series.labels = labels != null ? labels : new ArrayList<>();
        assignPrimaryOrFacet(series, ChartType.VIOLINPLOT);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // K线图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot candlestick(IMatrix data) { return candlestick(data, null); }
    @SuppressWarnings("unchecked")
    public SvgPlot candlestick(IMatrix data, List<String> dates) {
        SeriesData s = new SeriesData("Candlestick", null, null, new PlotStyle(), "candlestick");
        s.extraData.put("matrixData", data);
        if (dates != null) s.labels = new ArrayList<>(dates);
        assignPrimaryOrFacet(s, ChartType.CANDLESTICK);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 漏斗图
    // ──────────────────────────────────────────────────────

    public SvgPlot funnel(IVector y) {
        SeriesData s = new SeriesData("Funnel", null, (IVector<Double>) y, new PlotStyle(), "funnel");
        assignPrimaryOrFacet(s, ChartType.FUNNEL);
        return this;
    }
    public SvgPlot funnel(IVector y, List<String> labels) {
        SeriesData s = new SeriesData("Funnel", null, (IVector<Double>) y, new PlotStyle(), "funnel");
        s.labels = labels != null ? labels : new ArrayList<>();
        assignPrimaryOrFacet(s, ChartType.FUNNEL);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 桑基图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links) {
        SeriesData s = new SeriesData("Sankey", null, null, new PlotStyle(), "sankey");
        s.extraData.put("nodes", nodes);
        s.extraData.put("links", links);
        assignPrimaryOrFacet(s, ChartType.SANKEY);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 旭日图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot sunburst(Map<String, Object> tree) {
        SeriesData s = new SeriesData("Sunburst", null, null, new PlotStyle(), "sunburst");
        s.extraData.put("treeData", tree);
        assignPrimaryOrFacet(s, ChartType.SUNBURST);
        return this;
    }

    @Override public IPlot sunburst(List<Map<String, Object>> data) {
        if (!data.isEmpty()) sunburst(data.get(0));
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 矩形树图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot treemap(List<Map<String, Object>> data) {
        SeriesData s = new SeriesData("Treemap", null, null, new PlotStyle(), "treemap");
        s.extraData.put("treeData", data);
        assignPrimaryOrFacet(s, ChartType.TREEMAP);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 树图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot tree(Map<String, Object> treeData, String rootLabel) {
        SeriesData s = new SeriesData("Tree", null, null, new PlotStyle(), "tree");
        s.extraData.put("treeData", treeData);
        assignPrimaryOrFacet(s, ChartType.TREE);
        return this;
    }

    @Override public IPlot tree(List<Map<String, Object>> data) {
        if (data == null || data.isEmpty()) return this;
        Map<String, Object> wrap = new LinkedHashMap<>();
        wrap.put("name", "");
        wrap.put("children", new ArrayList<>(data));
        tree(wrap, "");
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 关系图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links) {
        SeriesData s = new SeriesData("Graph", null, null, new PlotStyle(), "graph");
        s.extraData.put("nodes", nodes);
        s.extraData.put("links", links);
        assignPrimaryOrFacet(s, ChartType.GRAPH);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 平行坐标图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot parallel(IMatrix data, List<String> dimensions) {
        SeriesData s = new SeriesData("Parallel", null, null, new PlotStyle(), "parallel");
        s.extraData.put("matrixData", data);
        s.extraData.put("dimensions", dimensions);
        assignPrimaryOrFacet(s, ChartType.PARALLEL);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 主题河流图
    // ──────────────────────────────────────────────────────

    @SuppressWarnings("unchecked")
    public SvgPlot themeRiver(List<Map<String, Object>> data) {
        SeriesData s = new SeriesData("ThemeRiver", null, null, new PlotStyle(), "theme_river");
        s.extraData.put("riverData", data);
        assignPrimaryOrFacet(s, ChartType.THEME_RIVER);
        return this;
    }

    @Override public IPlot themeRiver(List<Map<String, Object>> data, List<String> categories) {
        themeRiver(data);
        // LOOP3：categories 曾被完全忽略；存入 extraData 供渲染器过滤主题列
        if (categories != null && !categories.isEmpty() && !seriesList.isEmpty()) {
            seriesList.get(seriesList.size() - 1).extraData.put("riverCategories", new ArrayList<>(categories));
        }
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 仪表盘
    // ──────────────────────────────────────────────────────

    public SvgPlot gaugeWithLabel(double value, double min, double max, String label) {
        SeriesData s = new SeriesData("Gauge", null, null, new PlotStyle(), "gauge");
        s.extraData.put("value", value);
        s.extraData.put("min", min);
        s.extraData.put("max", max);
        s.extraData.put("label", label);
        assignPrimaryOrFacet(s, ChartType.GAUGE);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 链式配置方法
    // ──────────────────────────────────────────────────────

    public SvgPlot title(String titleText) { chartConfig.title = titleText; return this; }
    public SvgPlot title(String titleText, String subtitleText) {
        chartConfig.title = titleText; chartConfig.subtitle = subtitleText; return this;
    }
    public SvgPlot xlabel(String name) { chartConfig.xlabel = name; return this; }
    public SvgPlot ylabel(String name) { chartConfig.ylabel = name; return this; }
    public SvgPlot size(int width, int height) { chartConfig.width = width; chartConfig.height = height; return this; }

    // ========== Legend fluent API ==========

    @Override
    public IPlot legend() {
        chartConfig.showLegend = true;
        return legend(LegendPositions.BEST);
    }

    @Override
    public IPlot legend(String position) {
        this.legendPosition = LegendPositions.sanitize(position);
        chartConfig.showLegend = true;
        return this;
    }

    @Override
    public IPlot legend(boolean show) {
        chartConfig.showLegend = show;
        return this;
    }

    public SvgPlot theme(String themeName) { this.theme = themeName; return this; }
    public String getTheme() { return theme; }

    /**
     * 设置 scatter 像素桶降采样上限（{@code <=0} 不限制；默认 5000）。
     * 2026-10-02：大数据散点曾无上限生成 SVG 元素。
     */
    public SvgPlot maxScatterPoints(int maxPoints) {
        chartConfig.maxScatterPoints = maxPoints;
        return this;
    }

    /** HTML 导出是否内联交互 JS（tooltip+缩放）。默认 false=严格 CSP 静态页。 */
    public SvgPlot interactiveHtml(boolean enabled) {
        chartConfig.interactiveHtml = enabled;
        return this;
    }

    @Override
    public SvgPlot show() {
        if (PlotHostBridge.trySendToIde(this)) {
            return this;
        }
        if (SvgPlotFigureWindow.tryOpen(this)) {
            return this;
        }
        try {
            Path tmp = Files.createTempFile("yishape-chart-", ".svg");
            tmp.toFile().deleteOnExit(); // headless 回退曾泄漏临时文件
            Files.writeString(tmp, toSvgString(), StandardCharsets.UTF_8);
            Desktop.getDesktop().browse(tmp.toUri());
        } catch (Exception ex) {
            // Headless / no browser：必须留诊断线索，禁止静默
            if (log.isWarnEnabled()) {
                log.warn("show() fallback failed (headless or no browser): {}", ex.toString());
            }
        }
        return this;
    }

    // ──────────────────────────────────────────────────────
    // 导出方法
    // ──────────────────────────────────────────────────────

    /** 生成真正的矢量SVG文件 */
    @Override
    public SvgPlot saveAsSvg(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            // 曾静默 return this：报告成功却不写文件
            throw new PlotException(Messages.get("plot.export.empty_chart"));
        }
        try {
            Files.writeString(Path.of(filename), toSvgString(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            throw new PlotException(Messages.get("plot.save_failed", e.getMessage()), e);
        }
        return this;
    }

    public String toSvgString() {
        finalizeFacetSubplotsIfNeeded();
        chartConfig.legendPosition = this.legendPosition;
        if (seriesList.isEmpty()) return placeholderSvg();
        SeriesData series = seriesList.get(0);
        AbstractSvgChartRenderer renderer = renderers.get(series.type);
        if (renderer != null) {
            return renderer.renderMulti(seriesList, chartConfig, theme);
        }
        return placeholderSvg();
    }


    private static String escapeXmlText(String raw) {
        if (raw == null) {
            return "";
        }
        return raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

    private String placeholderSvg() {
        return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n" +
               "<svg xmlns=\"http://www.w3.org/2000/svg\" " +
               "width=\"" + chartConfig.width + "\" height=\"" + chartConfig.height + "\">\n" +
               "<rect width=\"100%\" height=\"100%\" fill=\"#f9fafb\"/>\n" +
               "<text x=\"50%\" y=\"50%\" text-anchor=\"middle\" dy=\".3em\" " +
               "font-family=\"Arial\" font-size=\"14\" fill=\"#6b7280\">" +
               escapeXmlText(Messages.get("plot.unsupported_chart", currentChartType)) + "</text>\n</svg>\n";
    }

    // ──────────────────────────────────────────────────────
    // IPlot: Style-string and PlotStyle overloads
    // ──────────────────────────────────────────────────────

    @Override public IPlot line(IVector x, IVector y, String styleString) {
        // 曾静默丢弃 styleString；现经 StyleExpression 解析并应用到 series 样式
        SeriesData s = new SeriesData("Line", x, (IVector<Double>) y,
                com.yishape.lab.math.plot.StyleExpression.parse(styleString), "line");
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this;
    }
    @Override public IPlot line(IVector x, IVector y, PlotStyle style) {
        SeriesData s = new SeriesData("Line", x, (IVector<Double>) y,
                style != null ? style : new PlotStyle(), "line");
        assignPrimaryOrFacet(s, ChartType.LINE);
        return this; // style 已在构造时写入 series
    }
    @Override public IPlot line(IVector y, String styleString) {
        line(y); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot line(IVector y, PlotStyle style) {
        line(y); applyStyleToLast(style); return this;
    }
    @Override public IPlot line(IVector x, IVector y, List<String> hue) {
        return assignHueGroupedCartesianSeries(x, y, hue, "line");
    }
    @Override public IPlot line(IVector x, IVector y, List<String> hue, List<String> styleGroup) {
        return assignHueGroupedCartesianSeries(x, y, hue, "line");
    }

    @Override public IPlot scatter(IVector x, IVector y, String styleString) {
        SeriesData s = new SeriesData("Scatter", x, (IVector<Double>) y,
                com.yishape.lab.math.plot.StyleExpression.parse(styleString), "scatter");
        assignPrimaryOrFacet(s, ChartType.SCATTER);
        return this;
    }
    @Override public IPlot scatter(IVector x, IVector y, PlotStyle style) {
        scatter(x, y); applyStyleToLast(style); return this;
    }
    @Override public IPlot scatter(IVector x, IVector y, List<String> hue) {
        return assignHueGroupedCartesianSeries(x, y, hue, "scatter");
    }

    @Override public IPlot pie(IVector x, String styleString) {
        pie(x); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot pie(IVector x, PlotStyle style) {
        pie(x); applyStyleToLast(style); return this;
    }
    @Override public IPlot pie(IVector x, List<String> labels, PlotStyle style) {
        pie(x);
        applyPieLabels(labels);
        applyStyleToLast(style);
        return this;
    }
    @Override public IPlot pie(IVector x, List<String> labels, String styleString) {
        pie(x);
        applyPieLabels(labels);
        applyStyleStringToLast(styleString);
        return this;
    }

    /**
     * 将样式应用到「刚刚创建」的序列。
     * LOOP2：facet/subplot 模式下序列写入 facetCells 而非 seriesList——必须优先写格子，
     * 否则样式被静默丢弃或污染旧序列。
     */
    private void applyStyleToLast(PlotStyle style) {
        if (style == null) {
            return;
        }
        SeriesData target = latestSeries();
        if (target != null) {
            target.style = style;
        }
    }

    private void applyStyleStringToLast(String styleString) {
        if (styleString == null || styleString.isBlank()) {
            return;
        }
        SeriesData target = latestSeries();
        if (target != null) {
            target.style = com.yishape.lab.math.plot.StyleExpression.parse(styleString);
        }
    }

    /** 最近创建的序列：facet 模式取当前格，否则取 seriesList 末尾。 */
    private SeriesData latestSeries() {
        if (facetMode && facetCells != null && facetCursor >= 0 && facetCursor < facetCells.length
                && facetCells[facetCursor] != null) {
            return facetCells[facetCursor];
        }
        if (!seriesList.isEmpty()) {
            return seriesList.get(seriesList.size() - 1);
        }
        return null;
    }


    private IPlot assignHueGroupedCartesianSeries(IVector x, IVector y, List<String> hue, String type) {
        if (hue == null || hue.isEmpty() || x == null || y == null) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        int n = Math.min(x.length(), Math.min(y.length(), hue.size()));
        if (n <= 0) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        java.util.LinkedHashMap<String, java.util.List<Integer>> buckets = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            String key = hue.get(i) != null ? hue.get(i) : ("G" + i);
            buckets.computeIfAbsent(key, k -> new java.util.ArrayList<>()).add(i);
        }
        if (buckets.size() <= 1) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        abandonFacet();
        currentChartType = ChartType.LINE;
        seriesList.clear();
        chartConfig.showLegend = true;
        for (java.util.Map.Entry<String, java.util.List<Integer>> e : buckets.entrySet()) {
            java.util.List<Integer> idx = e.getValue();
            double[] xs = new double[idx.size()];
            double[] ys = new double[idx.size()];
            for (int j = 0; j < idx.size(); j++) {
                int k = idx.get(j);
                xs[j] = ((Number) x.get(k)).doubleValue();
                ys[j] = ((Number) y.get(k)).doubleValue();
            }
            SeriesData s = new SeriesData(e.getKey(), Linalg.vector(xs), Linalg.vector(ys), new PlotStyle(), type);
            seriesList.add(s);
        }
        return this;
    }

    private void applyPieLabels(List<String> labels) {
        if (labels == null || seriesList.isEmpty()) {
            return;
        }
        seriesList.get(0).labels = new ArrayList<>(labels);
    }

    @Override public IPlot bar(IVector y, String styleString) {
        bar(y); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot bar(IVector y, List<String> hue) {
        return assignHueGroupedBarSeries(null, y, hue);
    }
    @Override public IPlot bar(IVector y, PlotStyle style) {
        bar(y); applyStyleToLast(style); return this;
    }
    @Override public IPlot bar(IVector y, List<String> hue, PlotStyle style) {
        assignHueGroupedBarSeries(null, y, hue);
        applyStyleToLast(style);
        return this;
    }
    @Override public IPlot bar(IVector y, List<String> hue, String styleString) {
        assignHueGroupedBarSeries(null, y, hue);
        applyStyleStringToLast(styleString);
        return this;
    }
    @Override public IPlot bar(List<String> xticks, IVector y) {
        // 曾静默丢弃 xticks → 无类别标签的柱图
        bar(y);
        if (!seriesList.isEmpty() && xticks != null) {
            seriesList.get(seriesList.size() - 1).labels = new ArrayList<>(xticks);
        }
        return this;
    }
    @Override public IPlot bar(List<String> xticks, IVector y, List<String> hue) {
        return assignHueGroupedBarSeries(xticks, y, hue);
    }

    /**
     * hue 分组垂直柱状图：每个 hue 值一个 SeriesData（所属类目保留数值，其余为 0），
     * 交给 {@link SvgBarRenderer#renderGroupedBars} 并排绘制。
     */
    private IPlot assignHueGroupedBarSeries(List<String> xticks, IVector y, List<String> hue) {
        if (hue == null || hue.isEmpty() || y == null) {
            return bar(xticks, y);
        }
        int n = Math.min(y.length(), hue.size());
        if (n <= 0) {
            return bar(xticks, y);
        }
        abandonFacet();
        currentChartType = ChartType.BAR;
        seriesList.clear();
        chartConfig.showLegend = true;
        java.util.LinkedHashMap<String, java.util.List<Integer>> buckets = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            String key = hue.get(i) != null ? hue.get(i) : ("G" + i);
            buckets.computeIfAbsent(key, k -> new java.util.ArrayList<>()).add(i);
        }
        if (buckets.size() <= 1) {
            return bar(xticks, y);
        }
        for (java.util.Map.Entry<String, java.util.List<Integer>> e : buckets.entrySet()) {
            double[] ys = new double[n];
            java.util.List<Integer> idx = e.getValue();
            for (int j = 0; j < idx.size(); j++) {
                int k = idx.get(j);
                ys[k] = ((Number) y.get(k)).doubleValue();
            }
            SeriesData s = new SeriesData(e.getKey(), null, Linalg.vector(ys), new PlotStyle(), "bar");
            // LOOP5：未提供 xticks 时生成默认类别标签（曾 hue 分组后无类目标签）
            if (xticks != null) {
                s.labels = new ArrayList<>(xticks);
            } else {
                List<String> def = new ArrayList<>(n);
                for (int i = 0; i < n; i++) {
                    def.add(Messages.get("plot.bar.default_category", i + 1));
                }
                s.labels = def;
            }
            seriesList.add(s);
        }
        return this;
    }

    @Override public IPlot hist(IVector x, boolean fittingLine) {
        pendingFittingLine = fittingLine;
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, String styleString) {
        pendingFittingLine = fittingLine;
        histogram(x); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style) {
        pendingFittingLine = fittingLine;
        histogram(x); applyStyleToLast(style); return this;
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style, Integer bins) {
        pendingFittingLine = fittingLine;
        histogram(x, bins != null ? bins : 10);
        applyStyleToLast(style);
        return this;
    }

    @Override public IPlot polarBar(IVector data, List<String> categories, String styleString) {
        polarBar(data, categories); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot polarBar(IVector data, List<String> categories, PlotStyle style) {
        polarBar(data, categories); applyStyleToLast(style); return this;
    }

    @Override public IPlot polarLine(IVector data, List<String> categories, String styleString) {
        polarLine(data, categories); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot polarLine(IVector data, List<String> categories, PlotStyle style) {
        polarLine(data, categories); applyStyleToLast(style); return this;
    }

    @Override public IPlot polarScatter(IVector data, List<String> categories, String styleString) {
        polarScatter(data, categories); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot polarScatter(IVector data, List<String> categories, PlotStyle style) {
        polarScatter(data, categories); applyStyleToLast(style); return this;
    }

    @Override public IPlot boxplot(IVector data, List<String> labels, String styleString) {
        boxplot(data, labels); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot boxplot(IVector data, List<String> labels, PlotStyle style) {
        boxplot(data, labels); applyStyleToLast(style); return this;
    }

    @Override public IPlot violinplot(IVector data, String styleString) {
        violinplot(data, (List<String>) null); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot violinplot(IVector data, PlotStyle style) {
        violinplot(data, (List<String>) null); applyStyleToLast(style); return this;
    }
    @Override public IPlot violinplot(IVector data, List<String> labels, String styleString) {
        violinplot(data, labels); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot violinplot(IVector data, List<String> labels, PlotStyle style) {
        violinplot(data, labels); applyStyleToLast(style); return this;
    }

    @Override public IPlot candlestick(IMatrix data, List<String> dates, String styleString) {
        candlestick(data, dates); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot candlestick(IMatrix data, List<String> dates, PlotStyle style) {
        candlestick(data, dates); applyStyleToLast(style); return this;
    }

    @Override public IPlot funnel(IVector data, List<String> labels, String styleString) {
        funnel(data, labels); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot funnel(IVector data, List<String> labels, PlotStyle style) {
        funnel(data, labels); applyStyleToLast(style); return this;
    }

    @Override public IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links, String styleString) {
        sankey(nodes, links); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot sankey(List<Map<String, Object>> nodes, List<Map<String, Object>> links, PlotStyle style) {
        sankey(nodes, links); applyStyleToLast(style); return this;
    }

    @Override public IPlot sunburst(List<Map<String, Object>> data, String styleString) {
        sunburst(data); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot sunburst(List<Map<String, Object>> data, PlotStyle style) {
        sunburst(data); applyStyleToLast(style); return this;
    }

    @Override public IPlot themeRiver(List<Map<String, Object>> data, List<String> categories, String styleString) {
        themeRiver(data, categories); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot themeRiver(List<Map<String, Object>> data, List<String> categories, PlotStyle style) {
        themeRiver(data, categories); applyStyleToLast(style); return this;
    }

    @Override public IPlot tree(List<Map<String, Object>> data, String styleString) {
        tree(data); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot tree(List<Map<String, Object>> data, PlotStyle style) {
        tree(data); applyStyleToLast(style); return this;
    }

    @Override public IPlot treemap(List<Map<String, Object>> data, String styleString) {
        treemap(data); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot treemap(List<Map<String, Object>> data, PlotStyle style) {
        treemap(data); applyStyleToLast(style); return this;
    }

    @Override public IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links, String styleString) {
        graph(nodes, links); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot graph(List<Map<String, Object>> nodes, List<Map<String, Object>> links, PlotStyle style) {
        graph(nodes, links); applyStyleToLast(style); return this;
    }

    @Override public IPlot parallel(IMatrix data, List<String> dimensions, String styleString) {
        parallel(data, dimensions); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot parallel(IMatrix data, List<String> dimensions, PlotStyle style) {
        parallel(data, dimensions); applyStyleToLast(style); return this;
    }

    @Override public IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels, String styleString) {
        heatmap(data, xLabels, yLabels); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot heatmap(IMatrix data, List<String> xLabels, List<String> yLabels, PlotStyle style) {
        heatmap(data, xLabels, yLabels); applyStyleToLast(style); return this;
    }

    @Override public IPlot radar(IVector data, List<String> indicators, String styleString) {
        radar(data, indicators); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot radar(IVector data, List<String> indicators, PlotStyle style) {
        radar(data, indicators); applyStyleToLast(style); return this;
    }

    // gauge methods - IPlot gauge(value,max,min) not supported (existing gauge(value,min,max,label) exists)

    // ──────────────────────────────────────────────────────
    // IPlot: Style/Theme system methods
    // SVG 后端不支持的样式系统 API：抛异常而非静默 no-op（曾返回 this 毫无效果）
    // ──────────────────────────────────────────────────────

    @Override public IPlot setDefaultStyle(PlotStyle style) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "setDefaultStyle"));
    }
    @Override public IPlot setPalette(String paletteName) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "setPalette"));
    }
    @Override public IPlot enableStyleSystem(boolean enabled) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "enableStyleSystem"));
    }
    @Override public IPlot enableThemeSystem(boolean enabled) { return this; }
    @Override public IPlot applyTheme(String themeName) { this.theme = themeName; return this; }
    @Override public IPlot createGradientTheme(String themeName, String startColor, String endColor, String backgroundColor) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "createGradientTheme"));
    }
    @Override public IPlot createMonochromeTheme(String themeName, String baseColor, String backgroundColor) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "createMonochromeTheme"));
    }

    // ──────────────────────────────────────────────────────
    // IPlot: Seaborn/Matplotlib-style Cartesian extensions
    // ──────────────────────────────────────────────────────

    @Override public IPlot xscale(PlotAxisScale scale) {
        if (scale != null) {
            chartConfig.xAxisScale = scale;
        }
        return this;
    }
    @Override public IPlot yscale(PlotAxisScale scale) {
        if (scale != null) {
            chartConfig.yAxisScale = scale;
        }
        return this;
    }
    @Override public IPlot y2label(String label) {
        chartConfig.y2AxisLabel = label != null ? label : "";
        return this;
    }

    @Override public IPlot barh(List<String> categories, IVector values) {
        SeriesData series = new SeriesData("BarH", null, (IVector<Double>) values, new PlotStyle(), "bar");
        series.labels = categories != null ? new ArrayList<>(categories) : new ArrayList<>();
        series.extraData.put("horizontal", true);
        assignPrimaryOrFacet(series, ChartType.BAR);
        return this;
    }

    @Override public IPlot barStacked(List<String> categories, IMatrix values, List<String> layerNames) {
        abandonFacet();
        if (values == null || categories == null) {
            throw new PlotException(Messages.get("plot.parallel.categories_null"));
        }
        int rows = values.getRowNum();
        int cols = values.getColNum();
        if (cols != categories.size()) {
            throw new PlotException(Messages.get("plot.parallel.category_count_mismatch"));
        }
        String[] palette = new ThemeManager(theme).getColorPalette();
        currentChartType = ChartType.BAR;
        seriesList.clear();
        for (int r = 0; r < rows; r++) {
            double[] colVals = new double[cols];
            for (int c = 0; c < cols; c++) {
                colVals[c] = values.get(r, c);
            }
            String name = layerNames != null && r < layerNames.size()
                ? layerNames.get(r) : ("L" + (r + 1));
            PlotStyle style = PlotStyle.defaultStyle();
            style.setColor(palette[r % palette.length]);
            SeriesData series = new SeriesData(name, null, Linalg.vector(colVals), style, "bar");
            series.labels = new ArrayList<>(categories);
            series.extraData.put("stacked", true);
            seriesList.add(series);
        }
        return this;
    }

    @Override public IPlot errorbar(IVector x, IVector y, IVector yerr) {
        errorBar(x, y, yerr); return this;
    }

    @Override public IPlot regplot(IVector x, IVector y) { return regplot(x, y, false); }
    @Override public IPlot regplot(IVector x, IVector y, boolean confidenceBand) {
        abandonFacet();
        int n = x.length();
        if (n < 2 || y == null || y.length() != n) {
            // n<1 时 cov/=(n-1) 除零；长度不齐时 meanValue/循环越界
            throw new PlotException(Messages.get("plot.data.insufficient", 2));
        }
        double xm = (x.meanValue());
        double ym = (y.meanValue());
        double sx = (x.stdValue());
        double cov = 0;
        for (int i = 0; i < n; i++) {
            cov += ((x.get(i)) - xm) * ((y.get(i)) - ym);
        }
        cov /= (n - 1);
        double slope = cov / (sx * sx + 1e-10);
        double intercept = ym - slope * xm;

        double xMin = (x.minValue());
        double xMax = (x.maxValue());
        IVector<Double> xLine = Linalg.linspace(xMin, xMax, 50);
        int nLine = xLine.length();
        double[] yLineArr = new double[nLine];
        for (int i = 0; i < nLine; i++) {
            yLineArr[i] = slope * (xLine.get(i)) + intercept;
        }

        SeriesData s = new SeriesData("Regplot", null, null, new PlotStyle(), "regplot");
        double[] xArr = new double[n];
        double[] yArr = new double[n];
        for (int i = 0; i < n; i++) {
            xArr[i] = (x.get(i));
            yArr[i] = (y.get(i));
        }
        s.extraData.put("xData", xArr);
        s.extraData.put("yData", yArr);
        s.extraData.put("xLine", xLine.toDoubleArray());
        s.extraData.put("yLine", yLineArr);

        if (confidenceBand && n > 2) {
            double rss = 0;
            for (int i = 0; i < n; i++) {
                double xi = (x.get(i));
                double yi = (y.get(i));
                double yhat = slope * xi + intercept;
                rss += (yi - yhat) * (yi - yhat);
            }
            double residualSe = Math.sqrt(rss / (n - 2));
            double ssX = 0;
            for (int i = 0; i < n; i++) {
                double dx = (x.get(i)) - xm;
                ssX += dx * dx;
            }
            double sxx = ssX + 1e-15;
            // t_{0.975, n-2}：小样本用正态 1.96 会系统性低估带宽（n=5 时真值 3.182，偏窄 38%）
            double tc = PlotStats.studentTCrit975(n - 2);
            double[] yErrLow = new double[nLine];
            double[] yErrHigh = new double[nLine];
            for (int i = 0; i < nLine; i++) {
                double xi = (xLine.get(i));
                double seMean = residualSe * Math.sqrt(1.0 / n + (xi - xm) * (xi - xm) / sxx);
                double half = tc * seMean;
                yErrLow[i] = yLineArr[i] - half;
                yErrHigh[i] = yLineArr[i] + half;
            }
            s.extraData.put("yErrLow", yErrLow);
            s.extraData.put("yErrHigh", yErrHigh);
        } else if (confidenceBand) {
            double yGlobalMin = Double.MAX_VALUE, yGlobalMax = -Double.MAX_VALUE;
            for (int i = 0; i < n; i++) {
                double yv = (y.get(i));
                yGlobalMin = Math.min(yGlobalMin, yv);
                yGlobalMax = Math.max(yGlobalMax, yv);
            }
            double yRange = yGlobalMax - yGlobalMin;
            if (yRange == 0) yRange = 1;
            double[] yErrLow = new double[nLine];
            double[] yErrHigh = new double[nLine];
            for (int i = 0; i < nLine; i++) {
                yErrLow[i] = yLineArr[i] - yRange * 0.12;
                yErrHigh[i] = yLineArr[i] + yRange * 0.12;
            }
            s.extraData.put("yErrLow", yErrLow);
            s.extraData.put("yErrHigh", yErrHigh);
        }
        currentChartType = ChartType.REGPLOT;
        seriesList.clear();
        seriesList.add(s);
        title(Messages.get("plot.default_title.regplot"));
        return this;
    }

    @Override public IPlot qqplot(IVector data) {
        int n = data.length();
        double[] sorted = new double[n];
        for (int i = 0; i < n; i++) sorted[i] = (data.get(i));
        java.util.Arrays.sort(sorted);
        SeriesData s = new SeriesData("Qqplot", null, null, new PlotStyle(), "qqplot");
        s.extraData.put("sortedData", sorted);
        assignPrimaryOrFacet(s, ChartType.QQPLOT);
        title("Q-Q Plot");
        return this;
    }

    @Override public IPlot kdeplot(IVector data, int gridPoints, double bandwidth) {
        int n = data.length();
        if (n == 0) return this;
        double min = (data.minValue());
        double max = (data.maxValue());
        // LOOP 核对：带宽委托 PlotKde（单一实现源）；常数数据 PlotKde/调用方用正 epsilon
        double bw = bandwidth > 0 ? bandwidth : PlotKde.scottBandwidth(data);
        if (!(bw > 0) || Double.isNaN(bw)) {
            double span = max - min;
            bw = span > 0 ? span / 30 : Math.max(1e-8, Math.abs(max) * 1e-6 + 1e-8);
        }
        int gp = gridPoints > 0 ? gridPoints : 256;
        IVector<Double> xGrid = Linalg.linspace(min - 3 * bw, max + 3 * bw, gp);
        double[] density = new double[gp];
        for (int j = 0; j < gp; j++) {
            double xj = (xGrid.get(j));
            double sum = 0;
            for (int i = 0; i < n; i++) {
                double xi = (data.get(i));
                sum += Math.exp(-0.5 * Math.pow((xj - xi) / bw, 2));
            }
            density[j] = sum / (n * bw * Math.sqrt(2 * Math.PI));
        }
        IVector<Double> yDense = IVector.of(density);
        area(xGrid, yDense);
        return this;
    }

    @Override public IPlot subplots(int rows, int cols) {
        if (rows < 1 || cols < 1) {
            throw new PlotException(Messages.get("plot.subplots.min_size"));
        }
        pendingFacetLayout = null;
        pendingFacetColumnNames = null;
        facetMode = true;
        facetRows = rows;
        facetCols = cols;
        facetCells = new SeriesData[rows * cols];
        facetCursor = 0;
        seriesList.clear();
        return this;
    }

    /** 通用 facet_grid：rows×cols 格子，可选共享 X/Y 轴范围。 */
    public SvgPlot facetGrid(int rows, int cols, boolean shareX, boolean shareY) {
        subplots(rows, cols);
        chartConfig.facetShareX = shareX;
        chartConfig.facetShareY = shareY;
        return this;
    }

    @Override public IPlot subplot(int row, int col) {
        if (!facetMode || facetCells == null) {
            throw new PlotException(Messages.get("plot.subplots.call_first"));
        }
        if (row < 0 || col < 0 || row >= facetRows || col >= facetCols) {
            throw new PlotException(Messages.get("plot.subplot_out_of_bounds", row, col));
        }
        facetCursor = row * facetCols + col;
        return this;
    }

    public SvgPlot addSubplotSeries(SeriesData s) {
        if (facetMode && facetCells != null && facetCursor >= 0 && facetCursor < facetCells.length) {
            facetCells[facetCursor] = s;
        }
        return this;
    }

    @Override public IPlot pairplot(IMatrix data, List<String> columnNames, PairplotDiagonal diagonal) {
        return pairplotInternal(data, columnNames, diagonal, null);
    }

    /** hue 分组 pairplot：散点格按组着色，对角 KDE 按 hue 分色。 */
    @Override public IPlot pairplot(IMatrix data, List<String> columnNames,
                                    PairplotDiagonal diagonal, List<String> hue) {
        return pairplotInternal(data, columnNames, diagonal, hue);
    }

    private IPlot pairplotInternal(IMatrix data, List<String> columnNames,
                                   PairplotDiagonal diagonal, List<String> hue) {
        abandonFacet();
        if (data == null || data.getColNum() < 1 || data.getRowNum() < 1) {
            throw new PlotException(Messages.get("plot.pairplot.empty_matrix"));
        }
        int p = data.getColNum();
        List<String> names = new ArrayList<>();
        for (int j = 0; j < p; j++) {
            names.add(columnNames != null && j < columnNames.size()
                ? columnNames.get(j) : ("x" + j));
        }
        String[] palette = new ThemeManager(theme).getColorPalette();
        facetMode = true;
        facetRows = p;
        facetCols = p;
        facetCells = new SeriesData[p * p];
        PairplotDiagonal d = diagonal != null ? diagonal : PairplotDiagonal.KDE;
        int hueGroups = 0;
        java.util.LinkedHashMap<String, java.util.List<Integer>> hueBuckets = null;
        if (hue != null && !hue.isEmpty()) {
            hueBuckets = new java.util.LinkedHashMap<>();
            int hn = Math.min(data.getRowNum(), hue.size());
            for (int r = 0; r < hn; r++) {
                String key = hue.get(r) != null ? hue.get(r) : ("G" + r);
                hueBuckets.computeIfAbsent(key, k -> new java.util.ArrayList<>()).add(r);
            }
            hueGroups = hueBuckets.size();
        }

        // 每列只抽取一次（曾 O(p²·n)：每个格子重复 matrixColumnForPairplot）
        @SuppressWarnings("unchecked")
        IVector<Double>[] cols = new IVector[p];
        double[][] colArr = new double[p][];
        pendingPairplotColMin = new double[p];
        pendingPairplotColMax = new double[p];
        for (int j = 0; j < p; j++) {
            cols[j] = matrixColumnForPairplot(data, j);
            colArr[j] = SeriesData.toDoubleArray(cols[j]);
            double mn = Double.POSITIVE_INFINITY;
            double mx = Double.NEGATIVE_INFINITY;
            for (double v : colArr[j]) {
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            pendingPairplotColMin[j] = mn;
            pendingPairplotColMax[j] = mx;
            if (pendingPairplotColMax[j] - pendingPairplotColMin[j] == 0) {
                pendingPairplotColMax[j] = pendingPairplotColMin[j] + 1;
            }
        }
        for (int i = 0; i < p; i++) {
            for (int j = 0; j < p; j++) {
                int idx = i * p + j;
                if (i == j) {
                    IVector<Double> col = cols[i];
                    if (d == PairplotDiagonal.NONE) {
                        facetCells[idx] = new SeriesData(names.get(i), null, null, new PlotStyle(), "empty");
                    } else if (d == PairplotDiagonal.KDE) {
                        IVector<Double>[] xy = kdeForPairplotCell(col, 128, 0.0);
                        PlotStyle st = PlotStyle.defaultStyle();
                        st.setColor(palette[i % palette.length]);
                        SeriesData cell = new SeriesData(names.get(i), xy[0], xy[1], st, "line");
                        // hue 时对角改为 seaborn 式分组直方图（共享 bins），而非多条 KDE 曲线
                        if (hueBuckets != null && hueGroups > 1) {
                            addHueHistograms(cell, colArr[i], hueBuckets, palette);
                            // 主曲线仍保留全量 KDE 作底，分组直方图叠加其上
                        }
                        facetCells[idx] = cell;
                    } else {
                        PlotStyle st = PlotStyle.defaultStyle();
                        SeriesData s = new SeriesData(names.get(i), null, col, st, "histogram");
                        s.extraData.put("fittingLine", false);
                        if (hueBuckets != null && hueGroups > 1) {
                            addHueHistograms(s, colArr[i], hueBuckets, palette);
                        }
                        facetCells[idx] = s;
                    }
                } else {
                    // 复用已抽取的列（同一 IVector 引用，渲染只读）
                    PlotStyle st = PlotStyle.defaultStyle().marker("o").markerSize(4);
                    st.setColor(palette[0]);
                    String nm = names.get(j) + " vs " + names.get(i);
                    facetCells[idx] = new SeriesData(nm, cols[j], cols[i], st, "scatter");
                }
            }
        }
        pendingFacetLayout = "pairplot";
        pendingFacetColumnNames = names;
        if (hue != null && !hue.isEmpty()) {
            pendingFacetHolderHue = new ArrayList<>(hue);
        } else {
            pendingFacetHolderHue = null;
        }
        finalizeFacetSubplotsIfNeeded();
        currentChartType = ChartType.PAIRPLOT;
        chartConfig.showLegend = false;
        return this;
    }


    /**
     * seaborn 式对角分组直方图：全列共享 bins，每 hue 一组 counts。
     * extraData：hueHistBins（int nBins）、hueHistMin/Max、hueHistCounts（List&lt;double[]&gt;）、hueHistColors。
     */
    private static void addHueHistograms(SeriesData cell, double[] col,
                                         java.util.LinkedHashMap<String, java.util.List<Integer>> hueBuckets,
                                         String[] palette) {
        double mn = Double.POSITIVE_INFINITY, mx = Double.NEGATIVE_INFINITY;
        for (double v : col) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (!(mx > mn)) {
            mx = mn + 1;
        }
        int nBins = Math.min(12, Math.max(4, (int) Math.sqrt(col.length)));
        double binW = (mx - mn) / nBins;
        java.util.List<double[]> countsList = new java.util.ArrayList<>();
        java.util.List<String> colors = new java.util.ArrayList<>();
        int gi = 0;
        for (java.util.Map.Entry<String, java.util.List<Integer>> e : hueBuckets.entrySet()) {
            double[] counts = new double[nBins];
            for (int r : e.getValue()) {
                if (r < 0 || r >= col.length) continue;
                int b = (int) ((col[r] - mn) / binW);
                if (b >= nBins) b = nBins - 1;
                if (b < 0) b = 0;
                counts[b]++;
            }
            countsList.add(counts);
            colors.add(palette[gi % palette.length]);
            gi++;
        }
        cell.extraData.put("hueHistBins", nBins);
        cell.extraData.put("hueHistMin", mn);
        cell.extraData.put("hueHistMax", mx);
        cell.extraData.put("hueHistCounts", countsList);
        cell.extraData.put("hueHistColors", colors);
    }

    private static void putKdeMarginals(SeriesData holder, double[] xArr, double[] yArr) {
        IVector<Double> xv = Linalg.vector(xArr);
        IVector<Double> yv = Linalg.vector(yArr);
        // bandwidth=0 → PlotKde.scottBandwidth（与 kdeplot/violin 同一 Silverman 规则）
        IVector<Double>[] xPair = PlotKde.toVectors(PlotKde.evaluate(xv, 0, 128));
        IVector<Double>[] yPair = PlotKde.toVectors(PlotKde.evaluate(yv, 0, 128));
        holder.extraData.put("kdeXGrid", ((com.yishape.lab.math.linalg.IDoubleVector) xPair[0]).getData());
        holder.extraData.put("kdeXDensity", ((com.yishape.lab.math.linalg.IDoubleVector) xPair[1]).getData());
        holder.extraData.put("kdeYGrid", ((com.yishape.lab.math.linalg.IDoubleVector) yPair[0]).getData());
        holder.extraData.put("kdeYDensity", ((com.yishape.lab.math.linalg.IDoubleVector) yPair[1]).getData());
    }

    @Override public IPlot jointplot(IVector x, IVector y, JointplotMarginal marginal) {
        abandonFacet();
        if (x == null || y == null) {
            throw new PlotException(Messages.get("plot.data_null", "jointplot x/y"));
        }
        if (x.length() != y.length()) {
            throw new PlotException(Messages.get("plot.vector_length_mismatch", x.length(), y.length()));
        }
        double[] xArr = new double[x.length()];
        double[] yArr = new double[y.length()];
        for (int i = 0; i < x.length(); i++) {
            xArr[i] = (x.get(i));
            yArr[i] = (y.get(i));
        }
        SeriesData holder = new SeriesData("Jointplot", null, null, new PlotStyle(), "subplots");
        holder.extraData.put("facetLayout", "jointplot");
        holder.extraData.put("xData", xArr);
        holder.extraData.put("yData", yArr);
        holder.extraData.put("marginal", marginal != null ? marginal.name().toLowerCase() : "hist");
        if (marginal == JointplotMarginal.KDE) {
            putKdeMarginals(holder, xArr, yArr);
        }
        seriesList.clear();
        seriesList.add(holder);
        currentChartType = ChartType.JOINTPLOT;
        chartConfig.showLegend = false;
        return this;
    }

    /** kind="reg"：jointplot 叠加 OLS 拟合线 + t 置信带。 */
    @Override public IPlot jointplot(IVector x, IVector y, JointplotMarginal marginal, String kind) {
        jointplot(x, y, marginal);
        if ("reg".equalsIgnoreCase(kind) && !seriesList.isEmpty() && x != null && y != null
                && x.length() >= 2 && x.length() == y.length()) {
            double[] xd = SeriesData.toDoubleArray(x);
            double[] yd = SeriesData.toDoubleArray(y);
            double[] coef = PlotStats.ols(Linalg.vector(xd), Linalg.vector(yd));
            double slope = coef[0];
            double icept = coef[1];
            seriesList.get(0).extraData.put("regSlope", slope);
            seriesList.get(0).extraData.put("regIntercept", icept);
            // t 置信带（df=n-2），网格 16 点
            int n = xd.length;
            if (n >= 3) {
                double xm = 0;
                for (double v : xd) xm += v;
                xm /= n;
                double sxx = 0;
                double sse = 0;
                for (int i = 0; i < n; i++) {
                    double dx = xd[i] - xm;
                    sxx += dx * dx;
                    double r = yd[i] - (slope * xd[i] + icept);
                    sse += r * r;
                }
                int df = n - 2;
                double mse = sse / df;
                double tc = PlotStats.studentTCrit975(df);
                double xMin = Double.POSITIVE_INFINITY, xMax = Double.NEGATIVE_INFINITY;
                for (double v : xd) {
                    xMin = Math.min(xMin, v);
                    xMax = Math.max(xMax, v);
                }
                if (!(xMax > xMin)) {
                    xMax = xMin + 1;
                }
                int gp = 16;
                double[] bx = new double[gp];
                double[] lo = new double[gp];
                double[] hi = new double[gp];
                for (int i = 0; i < gp; i++) {
                    double xi = xMin + (xMax - xMin) * i / (gp - 1.0);
                    double se = Math.sqrt(mse * (1.0 / n + (xi - xm) * (xi - xm) / (sxx + 1e-15)));
                    double yhat = slope * xi + icept;
                    bx[i] = xi;
                    lo[i] = yhat - tc * se;
                    hi[i] = yhat + tc * se;
                }
                seriesList.get(0).extraData.put("regBandX", bx);
                seriesList.get(0).extraData.put("regBandLo", lo);
                seriesList.get(0).extraData.put("regBandHi", hi);
            }
        }
        return this;
    }

    /** 非对称误差棒：yerrLo 下侧额外半宽。 */
    @Override public IPlot errorbar(IVector x, IVector y, IVector yerr, IVector yerrLo) {
        errorbar(x, y, yerr);
        if (yerrLo != null && !seriesList.isEmpty()) {
            seriesList.get(seriesList.size() - 1).extraData.put("yerrLo", yerrLo);
        }
        return this;
    }

    /** ECDF：有序样本 + y=i/n 阶梯。 */
    @Override public IPlot ecdfplot(IVector data) {
        abandonFacet();
        if (data == null || data.length() == 0) {
            return this;
        }
        int n = data.length();
        double[] sorted = new double[n];
        for (int i = 0; i < n; i++) {
            sorted[i] = (data.get(i));
        }
        java.util.Arrays.sort(sorted);
        IVector<Double> xs = Linalg.vector(sorted);
        double[] ysArr = new double[n];
        for (int i = 0; i < n; i++) {
            ysArr[i] = (i + 1) / (double) n;
        }
        SeriesData s = new SeriesData("ECDF", xs, Linalg.vector(ysArr), new PlotStyle(), "step");
        seriesList.clear();
        seriesList.add(s);
        currentChartType = ChartType.STEP;
        title(Messages.get("plot.default_title.ecdf"));
        return this;
    }

    @Override public IPlot lineWithSecondaryY(IVector x, IVector yLeft, IVector yRight) {
        abandonFacet();
        currentChartType = ChartType.LINE;
        seriesList.clear();
        SeriesData left = new SeriesData("Y1", (IVector<Double>) x, (IVector<Double>) yLeft, new PlotStyle(), "line");
        left.yAxisIndex = 0;
        seriesList.add(left);
        SeriesData right = new SeriesData("Y2", (IVector<Double>) x, (IVector<Double>) yRight, new PlotStyle(), "line");
        right.yAxisIndex = 1;
        seriesList.add(right);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // IPlot: Advanced chart methods (IPlot signatures)
    // ──────────────────────────────────────────────────────

    @Override public IPlot radar(IVector data, List<String> indicators) {
        IVector[] arr = new IVector[] { data };
        radar(arr, indicators);
        return this;
    }

    @Override public IPlot gauge(double value, double max, double min) {
        // IPlot 契约 (value, max, min)；gaugeWithLabel 签名为 (value, min, max, label)——曾直接透传导致 min/max 互换
        return (IPlot) gaugeWithLabel(value, min, max, null);
    }

    @Override public IPlot gauge(double value, double max, double min, String styleString) {
        gauge(value, max, min); applyStyleStringToLast(styleString); return this;
    }
    @Override public IPlot gauge(double value, double max, double min, PlotStyle style) {
        gauge(value, max, min); applyStyleToLast(style); return this;
    }

    @Override public IPlot polarBar(IVector data, List<String> categories) {
        int n = data.length();
        if (n <= 0) return this;
        IVector theta = Linalg.linspace(0.0, 2 * Math.PI * (n - 1) / n, n);
        polarBar(theta, data);
        return this;
    }
    @Override public IPlot polarLine(IVector data, List<String> categories) {
        int n = data.length();
        IVector theta = Linalg.linspace(0.0, 2 * Math.PI * (n - 1) / n, n);
        polar(theta, data);
        return this;
    }
    @Override public IPlot polarScatter(IVector data, List<String> categories) {
        int n = data.length();
        IVector theta = Linalg.linspace(0.0, 2 * Math.PI * (n - 1) / n, n);
        polarScatter(theta, data);
        return this;
    }

    // ──────────────────────────────────────────────────────
    // IPlot: Export methods
    // ──────────────────────────────────────────────────────

    @Override
    public SvgPlot saveAsHtml(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            throw new PlotException(Messages.get("plot.export.empty_chart"));
        }
        try {
            SvgPlotHtmlExport.saveAsHtml(this, filename);
        } catch (Exception e) {
            throw new PlotException(Messages.get("plot.export.html_failed", e.getMessage()), e);
        }
        return this;
    }

    @Override
    public SvgPlot saveAsPng(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            throw new PlotException(Messages.get("plot.export.empty_chart"));
        }
        try {
            SvgPlotFigureSupport.exportPng(this, new java.io.File(filename));
        } catch (PlotException e) {
            throw e;
        } catch (Exception e) {
            throw new PlotException(Messages.get("plot.export.png_failed", e.getMessage()), e);
        }
        return this;
    }

    @Override
    public IPlot saveAsPdf(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            throw new PlotException(Messages.get("plot.export.empty_chart"));
        }
        // LOOP4：接通已有 Batik/PDFBox 导出路径（曾无条件抛 pdf_unsupported）
        SvgPlotFigureSupport.exportPdf(this, new java.io.File(filename));
        return this;
    }

    @Override public String toBase64Svg() {
        return Base64.getEncoder().encodeToString(toSvgString().getBytes(StandardCharsets.UTF_8));
    }
    @Override
    public String toBase64Png() {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            // 曾静默返回 ""；与 saveAsPng 一致：空图抛异常
            throw new PlotException(Messages.get("plot.export.empty_chart"));
        }
        try {
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            javax.imageio.ImageIO.write(SvgPlotFigureSupport.rasterizePlot(this), "png", baos);
            return Base64.getEncoder().encodeToString(baos.toByteArray());
        } catch (Exception e) {
            throw new PlotException(Messages.get("plot.export.png_encode_failed", e.getMessage()), e);
        }
    }

    @Override
    public String toHtml() {
        finalizeFacetSubplotsIfNeeded();
        return SvgPlotHtmlExport.toHtml(this);
    }
    @Override public String toJson() {
        finalizeFacetSubplotsIfNeeded();
        return com.yishape.lab.math.plot.ChartSpec.from(this).toJson();
    }

    // ──────────────────────────────────────────────────────
    // IPlot: Configuration methods
    // ──────────────────────────────────────────────────────

    @Override public void setTitle(String titleText) { chartConfig.title = titleText; }
    @Override public void setTitle(String titleText, String subtitleText) {
        chartConfig.title = titleText; chartConfig.subtitle = subtitleText;
    }
    @Override public void setXlabel(String name) { chartConfig.xlabel = name; }
    @Override public void setYlabel(String name) { chartConfig.ylabel = name; }
    @Override public void setXticks(com.yishape.lab.math.plot.AxisTicks xticks) {
        // 曾为空方法体：用户配置自定义刻度被静默忽略
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "setXticks"));
    }
    @Override public void setYticks(com.yishape.lab.math.plot.AxisTicks yticks) {
        throw new UnsupportedOperationException(Messages.get("plot.unsupported_by_backend", "setYticks"));
    }
}
