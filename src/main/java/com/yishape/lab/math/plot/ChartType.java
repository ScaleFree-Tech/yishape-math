package com.yishape.lab.math.plot;

import java.util.HashMap;
import java.util.Map;

/**
 * Chart type enumeration — single source of truth for renderer dispatch keys.
 * <p>2026-10-02：曾与 {@code SvgPlot} 渲染器 map 的字符串 key 双轨并存且漂移
 * （枚举缺 AREA/STEP/BUBBLE 等；HIST vs "histogram"、VIOLINPLOT vs "violin" 命名不一致）。
 * 现每个常量绑定 {@link #key()} 字符串，渲染器 map 与 {@code series.type} 统一走 key。</p>
 *
 * @author lteb2
 */
public enum ChartType {
    LINE("line"),
    SCATTER("scatter"),
    AREA("area"),
    STEP("step"),
    BUBBLE("bubble"),
    ERRORBAR("errorbar"),
    CI_BAND("ci_band"),
    BAR("bar"),
    BARH("barh"),
    BAR_STACKED("bar_stacked"),
    HIST("histogram"),
    /** 别名：历史拼写，与 {@link #HIST} 同 key。 */
    HISTOGRAM("histogram"),
    PIE("pie"),
    POLAR_BAR("polar_bar"),
    POLAR_LINE("polar_line"),
    POLAR_SCATTER("polar_scatter"),
    BOXPLOT("boxplot"),
    VIOLIN("violin"),
    /** 别名：历史拼写，与 {@link #VIOLIN} 同 key。 */
    VIOLINPLOT("violin"),
    CANDLESTICK("candlestick"),
    KDE("kde"),
    FUNNEL("funnel"),
    SANKEY("sankey"),
    SUNBURST("sunburst"),
    THEME_RIVER("theme_river"),
    TREE("tree"),
    TREEMAP("treemap"),
    GRAPH("graph"),
    PARALLEL("parallel"),
    HEATMAP("heatmap"),
    RADAR("radar"),
    GAUGE("gauge"),
    PAIRPLOT("pairplot"),
    JOINTPLOT("jointplot"),
    SUBPLOTS("subplots"),
    QQPLOT("qqplot"),
    REGPLOT("regplot"),
    NONE("");

    private static final Map<String, ChartType> BY_KEY = new HashMap<>();
    static {
        for (ChartType t : values()) {
            if (!t.key.isEmpty()) {
                BY_KEY.putIfAbsent(t.key, t); // 别名共享 key 时保留首个
            }
        }
    }

    private final String key;

    ChartType(String key) {
        this.key = key;
    }

    /** 渲染器 dispatch / {@code series.type} 使用的字符串 key。 */
    public String key() {
        return key;
    }

    /** 由字符串 key 反查；未知 key 返回 {@link #NONE}。 */
    public static ChartType fromKey(String key) {
        if (key == null) {
            return NONE;
        }
        return BY_KEY.getOrDefault(key, NONE);
    }
}
