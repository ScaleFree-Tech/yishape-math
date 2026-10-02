package com.yishape.lab.math.plot;

/**
 * 图表样式/配置能力（IPlot 拆分后的配置子接口）。
 * 流式 setter 返回 {@link IPlot} 以保持链式调用；命令式 setter 保留兼容。
 */
public interface ChartStyleConfig {

    // ========== 流式配置 ==========
    IPlot title(String titleText);
    IPlot title(String titleText, String subtitleText);
    IPlot xlabel(String name);
    IPlot ylabel(String name);
    IPlot size(int width, int height);
    IPlot theme(String theme);
    IPlot legend();
    IPlot legend(String position);
    IPlot legend(boolean show);
    IPlot xscale(PlotAxisScale scale);
    IPlot yscale(PlotAxisScale scale);
    IPlot y2label(String label);

    // ========== 主题 / 样式系统 ==========
    IPlot setDefaultStyle(PlotStyle style);
    IPlot setPalette(String paletteName);
    IPlot enableStyleSystem(boolean enabled);
    IPlot enableThemeSystem(boolean enabled);
    IPlot applyTheme(String themeName);
    IPlot createGradientTheme(String themeName, String startColor, String endColor, String backgroundColor);
    IPlot createMonochromeTheme(String themeName, String baseColor, String backgroundColor);

    // ========== 命令式 setter（兼容保留） ==========
    void setTitle(String titleText);
    void setTitle(String titleText, String subtitleText);
    void setXlabel(String name);
    void setYlabel(String name);
    /** SVG 后端不支持自定义刻度对象，调用抛 {@link UnsupportedOperationException}。 */
    void setXticks(AxisTicks xticks);
    /** 同 {@link #setXticks}。 */
    void setYticks(AxisTicks yticks);

    // ========== getter ==========
    int getWidth();
    int getHeight();
    String getTheme();
}
