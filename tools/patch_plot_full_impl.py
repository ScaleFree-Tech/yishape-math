#!/usr/bin/env python3
"""Log scale, hist fittingLine, axis mapping, PNG audit (no violin)."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def patch_svg_plot():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
    text = path.read_text(encoding="utf-8")
    if "private Boolean pendingFittingLine" not in text:
        text = text.replace(
            "    private Integer pendingBins = null;",
            "    private Integer pendingBins = null;\n    private Boolean pendingFittingLine = null;",
            1,
        )
    old_scale = """    @Override public IPlot xscale(PlotAxisScale scale) { return this; }
    @Override public IPlot yscale(PlotAxisScale scale) { return this; }"""
    new_scale = """    @Override public IPlot xscale(PlotAxisScale scale) {
        if (scale != null) {
            chartConfig.xAxisScale = scale;
        }
        return this;
    }
    @Override public IPlot yscale(PlotAxisScale scale) {
        if (scale != null) {
            chartConfig.yAxisScale = scale;
        }
        return this;
    }"""
    if old_scale in text:
        text = text.replace(old_scale, new_scale, 1)
    old_hist = """    @Override public IPlot hist(IVector x, boolean fittingLine) {
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, String styleString) {
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style) {
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style, Integer bins) {
        return histogram(x, bins != null ? bins : 10);
    }"""
    new_hist = """    @Override public IPlot hist(IVector x, boolean fittingLine) {
        pendingFittingLine = fittingLine;
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, String styleString) {
        pendingFittingLine = fittingLine;
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style) {
        pendingFittingLine = fittingLine;
        return histogram(x);
    }
    @Override public IPlot hist(IVector x, boolean fittingLine, PlotStyle style, Integer bins) {
        pendingFittingLine = fittingLine;
        return histogram(x, bins != null ? bins : 10);
    }"""
    if old_hist in text:
        text = text.replace(old_hist, new_hist, 1)
    old_body = """        if (pendingBins != null) {
            series.extraData.put("bins", pendingBins);
            pendingBins = null;
        }
        assignPrimaryOrFacet(series, ChartType.HIST);"""
    new_body = """        if (pendingBins != null) {
            series.extraData.put("bins", pendingBins);
            pendingBins = null;
        }
        if (pendingFittingLine != null) {
            series.extraData.put("fittingLine", pendingFittingLine);
            pendingFittingLine = null;
        }
        assignPrimaryOrFacet(series, ChartType.HIST);"""
    if old_body in text:
        text = text.replace(old_body, new_body, 1)
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlot.java")


def patch_abstract_renderer():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/AbstractSvgChartRenderer.java"
    text = path.read_text(encoding="utf-8")
    if "import com.yishape.lab.math.plot.svg.AxisScaleMapping;" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.ThemeManager;",
            "import com.yishape.lab.math.plot.PlotAxisScale;\nimport com.yishape.lab.math.plot.ThemeManager;\nimport com.yishape.lab.math.plot.svg.AxisScaleMapping;",
            1,
        )
    if "AxisScaleMapping.tickValue" not in text:
        old_grid = """        if (config.showGrid) {
            svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
            for (int i = 0; i <= yTicks; i++) {
                double y = cTop + i * cHeight / yTicks;
                svg.line(cLeft, y, cRight, y).done();
            }
            for (int i = 0; i <= xTicks; i++) {
                double x = cLeft + i * cWidth / xTicks;
                svg.line(x, cTop, x, cBottom).done();
            }
            svg.gEnd();
        }"""
        new_grid = """        if (config.showGrid) {
            svg.g().stroke(gridColor).strokeWidth(0.8).opacity(0.7).open();
            for (int i = 0; i <= yTicks; i++) {
                double val = AxisScaleMapping.tickValue(yMin, yMax, i, yTicks, config.yAxisScale);
                double y = AxisScaleMapping.toScreenY(config, val, yMin, yMax, config.yAxisScale);
                svg.line(cLeft, y, cRight, y).done();
            }
            for (int i = 0; i <= xTicks; i++) {
                double val = AxisScaleMapping.tickValue(xMin, xMax, i, xTicks, config.xAxisScale);
                double x = AxisScaleMapping.toScreenX(config, val, xMin, xMax, config.xAxisScale);
                svg.line(x, cTop, x, cBottom).done();
            }
            svg.gEnd();
        }"""
        text = text.replace(old_grid, new_grid, 1)
        old_xticks = """        for (int i = 0; i <= xTicks; i++) {
            double x = cLeft + i * cWidth / xTicks;
            double val = xMin + i * (xMax - xMin) / xTicks;
            svg.text(x, cBottom + 16, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(x, cBottom, x, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }"""
        new_xticks = """        for (int i = 0; i <= xTicks; i++) {
            double val = AxisScaleMapping.tickValue(xMin, xMax, i, xTicks, config.xAxisScale);
            double x = AxisScaleMapping.toScreenX(config, val, xMin, xMax, config.xAxisScale);
            svg.text(x, cBottom + 16, formatTickLabel(val))
               .textAnchor("middle").cssClass("tick-label").done();
            svg.line(x, cBottom, x, cBottom + 4).stroke(axisColor).strokeWidth(0.8).done();
        }"""
        text = text.replace(old_xticks, new_xticks, 1)
        old_yticks = """        for (int i = 0; i <= yTicks; i++) {
            double y = cBottom - i * cHeight / yTicks;
            double val = yMin + i * (yMax - yMin) / yTicks;
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }"""
        new_yticks = """        for (int i = 0; i <= yTicks; i++) {
            double val = AxisScaleMapping.tickValue(yMin, yMax, i, yTicks, config.yAxisScale);
            double y = AxisScaleMapping.toScreenY(config, val, yMin, yMax, config.yAxisScale);
            svg.text(cLeft - 6, y + 4, formatTickLabel(val))
               .textAnchor("end").cssClass("tick-label").done();
            svg.line(cLeft, y, cLeft - 4, y).stroke(axisColor).strokeWidth(0.8).done();
        }"""
        text = text.replace(old_yticks, new_yticks, 1)
    old_data = """    protected double dataToX(ChartConfig config, double xVal, double xMin, double xMax) {
        double chartWidth = config.width - config.paddingLeft - config.paddingRight;
        return config.paddingLeft + (xVal - xMin) / (xMax - xMin) * chartWidth;
    }

    protected double dataToY(ChartConfig config, double yVal, double yMin, double yMax) {
        double chartHeight = config.height - config.paddingTop - config.paddingBottom;
        return config.height - config.paddingBottom - (yVal - yMin) / (yMax - yMin) * chartHeight;
    }"""
    new_data = """    protected double dataToX(ChartConfig config, double xVal, double xMin, double xMax) {
        return AxisScaleMapping.toScreenX(config, xVal, xMin, xMax, config.xAxisScale);
    }

    protected double dataToY(ChartConfig config, double yVal, double yMin, double yMax) {
        return dataToY(config, yVal, yMin, yMax, config.yAxisScale);
    }

    protected double dataToY(ChartConfig config, double yVal, double yMin, double yMax, PlotAxisScale scale) {
        return AxisScaleMapping.toScreenY(config, yVal, yMin, yMax, scale);
    }"""
    if old_data in text:
        text = text.replace(old_data, new_data, 1)
    path.write_text(text, encoding="utf-8")
    print("patched AbstractSvgChartRenderer.java")


def patch_cartesian_renderer():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgCartesianRenderer.java"
    text = path.read_text(encoding="utf-8")
    if "AxisScaleMapping.padRange" not in text:
        text = text.replace(
            "import com.yishape.lab.math.plot.svg.RereSvgBuilder;",
            "import com.yishape.lab.math.plot.svg.AxisScaleMapping;\nimport com.yishape.lab.math.plot.svg.RereSvgBuilder;",
            1,
        )
        text = text.replace(
            "        return padRange(min, max);\n    }\n\n    @SuppressWarnings(\"unchecked\")\n    private double[] rangeY",
            "        return AxisScaleMapping.padRange(min, max, config.xAxisScale);\n    }\n\n    @SuppressWarnings(\"unchecked\")\n    private double[] rangeY",
            1,
        )
        text = text.replace(
            "        return padRange(min, max);\n    }\n\n    private double[] padRange",
            "        PlotAxisScale scale = yAxisIndex == 1 ? PlotAxisScale.LINEAR : config.yAxisScale;\n        return AxisScaleMapping.padRange(min, max, scale);\n    }\n\n    private double[] padRange",
            1,
        )
    if "dataToY(config, s.y.get(i), yMin, yMax, yScale)" not in text:
        text = re.sub(
            r"dataToY\(config, ([^,]+), yMin, yMax\)",
            r"dataToY(config, \1, yMin, yMax, yScale)",
            text,
        )
    path.write_text(text, encoding="utf-8")
    print("patched SvgCartesianRenderer.java")


def patch_config_coverage_test():
    path = ROOT / "src/test/java/com/yishape/lab/math/plot/svg/SvgPlotConfigCoverageTest.java"
    text = path.read_text(encoding="utf-8")
    if "hist_fitting" not in text:
        anchor = """    @Test
    void barWithCategoryLabelsAndStackedMatrix() throws Exception {"""
        insert = """    @Test
    void histogramWithFittingLine() throws Exception {
        double[] data = new double[120];
        for (int i = 0; i < data.length; i++) {
            data[i] = 10 + Math.random() * 8 + (Math.random() < 0.08 ? 25 : 0);
        }
        PlotVisualAuditSupport.exportAndAssert(
            Plots.ofSvg(720, 450).hist(Linalg.vector(data), true, 18).title("Hist + KDE fit"),
            SUB, "hist_fitting");
    }

"""
        text = text.replace(anchor, insert + anchor, 1)
    if "logSampleX()" not in text:
        text = text.replace(
            '                .line(sampleX(), sampleY())\n'
            '                .title("Log scale API (linear render)"),',
            '                .line(logSampleX(), logSampleY())\n'
            '                .title("Log-log line"),',
            1,
        )
        helper = """
    private static IVector<Double> logSampleX() {
        double[] lx = new double[30];
        for (int i = 0; i < 30; i++) {
            lx[i] = Math.pow(10, i * 0.15 + 0.5);
        }
        return Linalg.vector(lx);
    }

    private static IVector<Double> logSampleY() {
        double[] ly = new double[30];
        for (int i = 0; i < 30; i++) {
            double x = Math.pow(10, i * 0.15 + 0.5);
            ly[i] = x * x * 0.01 + 1;
        }
        return Linalg.vector(ly);
    }
"""
        text = text.replace(
            "    private static IMatrix randomMatrix(int rows, int cols) {",
            helper + "\n    private static IMatrix randomMatrix(int rows, int cols) {",
            1,
        )
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlotConfigCoverageTest.java")


def patch_all_chart_types_png():
    path = ROOT / "src/test/java/com/yishape/lab/math/plot/svg/AllChartTypesSvgTest.java"
    text = path.read_text(encoding="utf-8")
    if "PNG_DIR" not in text:
        text = text.replace(
            '    private static final String OUTPUT_DIR = "plot-visual-audit/svg";',
            '    private static final String OUTPUT_DIR = "plot-visual-audit/svg";\n'
            '    private static final String PNG_DIR = "plot-visual-audit/png/charts";',
            1,
        )
        text = text.replace(
            "        new File(OUTPUT_DIR).mkdirs();",
            "        new File(OUTPUT_DIR).mkdirs();\n        new File(PNG_DIR).mkdirs();",
            1,
        )
    if "saveAudit(" not in text:
        helper = """
    private static void saveAudit(com.yishape.lab.math.plot.IPlot plot, String baseName) throws Exception {
        plot.saveAsSvg(OUTPUT_DIR + "/" + baseName + ".svg");
        plot.saveAsPng(PNG_DIR + "/" + baseName + ".png");
    }

"""
        text = text.replace(
            "    @BeforeAll\n    static void setUp() {",
            helper + "    @BeforeAll\n    static void setUp() {",
            1,
        )
    text = re.sub(
        r"(Plots\.ofSvg\([^)]+\)(?:\.[\w]+\([^)]*\))+)\.saveAsSvg\(OUTPUT_DIR \+ \"/([^\"]+)\"\);",
        r'saveAudit(\1, "\2");',
        text,
    )
    path.write_text(text, encoding="utf-8")
    print("patched AllChartTypesSvgTest.java")


if __name__ == "__main__":
    patch_svg_plot()
    patch_abstract_renderer()
    patch_cartesian_renderer()
    patch_config_coverage_test()
    patch_all_chart_types_png()
    print("done")
