package com.yishape.lab.math.plot;

/**
 * 图表导出/展示能力（IPlot 拆分后的导出子接口）。
 * <p>能力诚实性：{@code saveAsPdf} 在 SVG 后端抛 {@link PlotException}
 * （PDF 需经 Swing 面板或外部转换）；{@code toJson} 在 SVG 后端抛
 * {@link UnsupportedOperationException}。调用方应按需检测或捕获。</p>
 */
public interface ChartExport {

    /** 打开交互图窗或交给 IDE 宿主（headless 时回退临时文件浏览器）。 */
    IPlot show();

    IPlot saveAsHtml(String filename);
    IPlot saveAsSvg(String filename);
    IPlot saveAsPng(String filename);
    IPlot saveAsPdf(String filename);

    String toBase64Svg();
    String toBase64Png();
    String toHtml();
    String toJson();
}
