package com.yishape.lab.math.plot;

/**
 * 二维绘图后端。
 * <ul>
 *   <li>{@link #Svg} — 本库内置矢量 SVG，无额外依赖</li>
 *   <li>{@link #JavaFx} — 桌面 JavaFX 画布，需 classpath 上的可选库 yishape-plot-ext</li>
 *   <li>{@link #Echarts} — 浏览器/ECharts HTML，需 classpath 上的可选库 yishape-plot-ext</li>
 * </ul>
 * 通过 {@link Plots#setProvider(PlotProvider)} 切换全局默认后端；未加载 plot-ext 时
 * {@link #JavaFx} / {@link #Echarts} 会在创建实例时抛出 {@link PlotException}。
 */
public enum PlotProvider {
    /** 内置 SVG 矢量后端（默认） */
    Svg,
    /** JavaFX 桌面后端（yishape-plot-ext） */
    JavaFx,
    /** ECharts Web 后端（yishape-plot-ext） */
    Echarts
}
