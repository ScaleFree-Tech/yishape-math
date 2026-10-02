package com.yishape.lab.math.plot;

import java.io.Serializable;

/**
 * Plotting interface - 2D chart capability aggregate.
 * <p>
 * 绘图接口（绘图能力聚合）。2026-10-02 起拆分为三个能力子接口：
 * <ul>
 *   <li>{@link Chart2d} — 全部画图方法（line/scatter/bar/统计图/结构图等）</li>
 *   <li>{@link ChartStyleConfig} — 标题/主题/坐标轴等配置</li>
 *   <li>{@link ChartExport} — show、saveAsSvg/Png/Html/Pdf、toBase64Svg/Png、toHtml、toJson</li>
 * </ul>
 * {@code IPlot} 同时继承三者——对既有调用方与后端实现方（含 yishape-plot-ext）源码兼容。
 * 新后端可只实现子接口。歧义重载的命名别名见 {@link Chart2d#scatterBubble} /
 * {@link Chart2d#scatterGrouped} / {@link Chart2d#barWithTicks}。
 *
 * <p><b>序列化说明</b>：接口保留 {@code extends Serializable} 以兼容既有声明，
 * 但当前内置 SVG 实现持有不可序列化字段，{@code ObjectOutputStream} 序列化
 * {@code SvgPlot} 会失败——持久化请导出 SVG/HTML，勿直接序列化图对象。</p>
 *
 * @author lteb2
 * @see Chart2d
 * @see ChartStyleConfig
 * @see ChartExport
 */
public interface IPlot extends Chart2d, ChartStyleConfig, ChartExport, Serializable {
}
