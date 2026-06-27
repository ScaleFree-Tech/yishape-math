#!/usr/bin/env python3
from pathlib import Path

svg_plot = Path(r"e:\work\yishape-math\src\main\java\com\yishape\lab\math\plot\svg\SvgPlot.java")
text = svg_plot.read_text(encoding="utf-8")

if "SvgPlotHtmlExport" not in text:
    text = text.replace(
        "import com.yishape.lab.math.plot.swing.SvgPlotFigureWindow;",
        "import com.yishape.lab.math.plot.figure.SvgPlotFigureSupport;\nimport com.yishape.lab.math.plot.swing.SvgPlotFigureWindow;",
    )

old = """    @Override public IPlot saveAsHtml(String filename) {
        throw new UnsupportedOperationException("SVG backend does not support HTML export");
    }
    @Override public IPlot saveAsPng(String filename) {
        throw new UnsupportedOperationException("SVG backend does not support PNG export");
    }"""

new = """    @Override
    public SvgPlot saveAsHtml(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            return this;
        }
        try {
            SvgPlotHtmlExport.saveAsHtml(this, filename);
        } catch (Exception e) {
            throw new PlotException("HTML 保存失败: " + e.getMessage(), e);
        }
        return this;
    }

    @Override
    public SvgPlot saveAsPng(String filename) {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            return this;
        }
        try {
            SvgPlotFigureSupport.exportPng(this, java.io.File.pathOf(filename));
        } catch (PlotException e) {
            throw e;
        } catch (Exception e) {
            throw new PlotException("PNG 保存失败: " + e.getMessage(), e);
        }
        return this;
    }"""

if old not in text:
    raise SystemExit("saveAs block not found")
text = text.replace(old, new, 1)

old2 = """    @Override public String toBase64Png() {
        throw new UnsupportedOperationException("SVG backend does not support PNG encoding");
    }
    @Override public String toHtml() {
        throw new UnsupportedOperationException("SVG backend does not support HTML export");
    }"""

new2 = """    @Override
    public String toBase64Png() {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            return "";
        }
        try {
            java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
            javax.imageio.ImageIO.write(SvgPlotFigureSupport.rasterizePlot(this), "png", baos);
            return Base64.getEncoder().encodeToString(baos.toByteArray());
        } catch (Exception e) {
            throw new PlotException("PNG 编码失败: " + e.getMessage(), e);
        }
    }

    @Override
    public String toHtml() {
        finalizeFacetSubplotsIfNeeded();
        if (seriesList.isEmpty()) {
            return SvgPlotHtmlExport.toHtml(this);
        }
        return SvgPlotHtmlExport.toHtml(this);
    }"""

if old2 not in text:
    raise SystemExit("toBase64 block not found")
text = text.replace(old2, new2, 1)

svg_plot.write_text(text, encoding="utf-8", newline="\n")
print("patched SvgPlot.java")
