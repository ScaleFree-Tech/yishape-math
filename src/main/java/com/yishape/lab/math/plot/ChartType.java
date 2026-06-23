package com.yishape.lab.math.plot;

/**
 * Chart type enumeration used by renderers to select rendering strategy.
 * Extracted from {@code JavaFxPlot.ChartType} to serve as shared infrastructure
 * for all plotting backends.
 *
 * @author lteb2
 */
public enum ChartType {
    LINE, SCATTER, PIE, BAR, HIST,
    POLAR_BAR, POLAR_LINE, POLAR_SCATTER,
    BOXPLOT, VIOLINPLOT, CANDLESTICK,
    FUNNEL, SANKEY, SUNBURST, THEME_RIVER,
    TREE, TREEMAP, GRAPH, PARALLEL,
    HEATMAP, RADAR, GAUGE, PAIRPLOT, JOINTPLOT, SUBPLOTS, QQPLOT, REGPLOT, NONE
}
