package com.yishape.lab.math.plot;

/**
 * 三维绘图后端提供者接口。
 * <p>
 * 实现类通过 Java SPI (ServiceLoader) 自动发现并注册到 {@link PlotFactory3d}。
 * yishape-plot-ext 库中的实现类会在加载时自动注册 EchartsGL 和 JavaFx 3D 后端。
 * </p>
 *
 * @author lteb2
 * @see PlotFactory3d
 * @see Plots.PlotProvider3d
 */
public interface IPlotProvider3d {

    /**
     * 返回此提供者支持的 {@link Plots.PlotProvider3d} 枚举值。
     *
     * @return 支持的3D绘图后端类型
     */
    Plots.PlotProvider3d supportedProvider3d();

    /**
     * 创建指定尺寸的3D绘图实例。
     *
     * @param width  图表宽度
     * @param height 图表高度
     * @return 新的 I3dPlot 实例
     */
    I3dPlot createPlot3d(int width, int height);

    /**
     * 创建指定尺寸和主题的3D绘图实例。
     *
     * @param width  图表宽度
     * @param height 图表高度
     * @param theme  主题名称
     * @return 新的 I3dPlot 实例
     */
    I3dPlot createPlot3d(int width, int height, String theme);
}
