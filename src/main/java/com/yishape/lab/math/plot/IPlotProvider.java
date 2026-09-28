package com.yishape.lab.math.plot;

/**
 * 绘图后端提供者接口。
 * <p>
 * 实现类通过 Java SPI (ServiceLoader) 自动发现并注册到 {@link PlotFactory}。
 * yishape-plot-ext 库中的实现类会在加载时自动注册 Echarts 和 JavaFx 后端。
 * </p>
 *
 * @author lteb2
 * @see PlotFactory
 * @see PlotProvider
 */
public interface IPlotProvider {

    /**
     * 返回此提供者支持的 {@link PlotProvider} 枚举值。
     *
     * @return 支持的绘图后端类型
     */
    PlotProvider supportedProvider();

    /**
     * 创建指定尺寸的绘图实例。
     *
     * @param width  图表宽度
     * @param height 图表高度
     * @return 新的 IPlot 实例
     */
    IPlot createPlot(int width, int height);

    /**
     * 创建指定尺寸和主题的绘图实例。
     *
     * @param width  图表宽度
     * @param height 图表高度
     * @param theme  主题名称
     * @return 新的 IPlot 实例
     */
    IPlot createPlot(int width, int height, String theme);
}
