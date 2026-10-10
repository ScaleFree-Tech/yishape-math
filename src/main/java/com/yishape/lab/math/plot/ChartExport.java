package com.yishape.lab.math.plot;

/**
 * 图表导出/展示能力（IPlot 拆分后的导出子接口）。
 * <p>能力说明：{@code saveAsPdf} 在 SVG 后端经 Batik/PDFBox 栅格化导出
 * （2026-10-02 LOOP4 接通，曾无条件抛异常）。{@code saveAs*} 与 {@code toBase64Png} 空图抛 {@link PlotException}；
 * {@code toJson}/{@code toHtml}/{@code toBase64Svg} 空图不抛。</p>
 */
public interface ChartExport {

    /** 打开交互图窗或交给 IDE 宿主（headless 时回退临时文件浏览器）。 */
    IPlot show();

    IPlot saveAsHtml(String filename);
    IPlot saveAsSvg(String filename);
    IPlot saveAsPng(String filename);
    /** PDF 导出（SVG 后端：栅格化嵌入 PDFBox 单页）。空图抛 {@link PlotException}。 */
    IPlot saveAsPdf(String filename);

    String toBase64Svg();
    /** Base64 PNG；空图抛 {@link PlotException} 而非返回空串。 */
    String toBase64Png();
    String toHtml();
    String toJson();
}
