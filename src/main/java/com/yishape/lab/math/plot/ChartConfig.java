package com.yishape.lab.math.plot;

/**
 * Chart configuration value object holding layout, axis, and display settings.
 * Extracted from {@code JavaFxChartRenderer.ChartConfig} to serve as shared infrastructure
 * for all plotting backends. JavaFX-specific fields ({@code backgroundColor} as
 * {@code javafx.scene.paint.Color}, {@code hitTestHandler}) have been removed or
 * converted to platform-neutral types.
 *
 * @author lteb2
 */
public class ChartConfig {
    public int width;
    public int height;
    public int paddingLeft = 80;
    public int paddingRight = 50;
    public int paddingTop = 80;
    public int paddingBottom = 80;
    public String title = "";
    public String subtitle = "";
    public String xlabel = "";
    public String ylabel = "";
    /** Background color as hex string (e.g. "#f8fafc"). */
    public String backgroundColor = "#f8fafc";
    public String theme = "default";
    public boolean showLegend = true;
    /** Legend position string (see {@link LegendPositions}). */
    public String legendPosition = LegendPositions.TOP_RIGHT;
    /** Pixel offset for legend relative to auto-layout position. */
    public double legendOffsetX = 0;
    public double legendOffsetY = 0;
    public boolean showGrid = true;
    public boolean enableAnimation = true;
    public int animationDuration = 1000;

    // Axis ranges
    public double[] xRange;
    public double[] yRange;

    /**
     * For jointplot etc. aligning with main chart: length=2 forces Cartesian axis range.
     */
    public double[] axisLockX;
    public double[] axisLockY;
    /** >0 limits X/Y tick count to reduce label overlap in small panes. */
    public int maxAxisTicks;

    /** Custom X-axis ticks; non-null takes priority in axis rendering. */
    public AxisTicks xAxisTicks;
    /**
     * When true, {@link #xAxisTicks} labels are drawn at slot centers
     * {@code (i+0.5)/n} (e.g. candlestick, categorical X axis).
     */
    public boolean centerCategoryXLabels = false;
    /** Custom Y-axis ticks. */
    public AxisTicks yAxisTicks;

    public PlotAxisScale xAxisScale = PlotAxisScale.LINEAR;
    public PlotAxisScale yAxisScale = PlotAxisScale.LINEAR;
    /** Optional label for secondary Y axis (when any series has yAxisIndex == 1). */
    public String y2AxisLabel = "";

    /**
     * Scatter 点数上限：超过时按像素桶降采样（每像素至多一点），防 SVG DOM 爆炸。
     * {@code <= 0} 表示不限制。2026-10-02 新增。
     */
    public int maxScatterPoints = 5000;

    /**
     * heatmap 单边最大格子数：rows*cols 超过 maxHeatmapCells² 时块均值聚合。
     * {@code <= 0} 表示不限制。默认 256。
     */
    public int maxHeatmapCells = 256;

    /**
     * HTML 导出是否内联交互 JS（tooltip+缩放）。默认 false=严格 CSP 静态页。
     */
    public boolean interactiveHtml = false;

    /** facet_grid：所有格子共享 X 范围。 */
    public boolean facetShareX = false;
    /** facet_grid：所有格子共享 Y 范围。 */
    public boolean facetShareY = false;
    /** 渲染期统计：log 轴丢弃的非正 Y 点数（0=无丢弃）。 */
    public transient int logDroppedY = 0;

    public ChartConfig(int width, int height) {
        this.width = width;
        this.height = height;
    }
}
