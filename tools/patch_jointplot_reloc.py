#!/usr/bin/env python3
"""Jointplot marginal kde vs hist — relocates existing kdeplot density loop only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SP = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
JR = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgJointplotRenderer.java"
DRAW = ROOT / "tools/jointplot_kde_draw.txt"


def extract_kde_loop(text: str) -> str:
    a = text.find("        double[] density = new double[gp];\n        for (int j = 0; j < gp; j++) {")
    b = text.find("        IVector<Double> yDense = IVector.of(density);", a)
    if a < 0 or b < 0:
        raise SystemExit("kde loop markers missing")
    return text[a:b]


def patch_svg_plot(loop_block: str):
    text = SP.read_text(encoding="utf-8")
    if "putJointplotKde" in text:
        print("SvgPlot ok")
        return

    wrapped_loop = (
        "        int gp = xGrid.length();\n"
        "        double[] out = new double[gp];\n"
        + loop_block.replace("density", "out").replace("xj = (xGrid.get(j))", "xj = xGrid.get(j)")
        + "        return out;\n"
    )

    helper = (
        "\n    private static void putJointplotKde(java.util.Map<String, Object> extra, double[] xArr, double[] yArr) {\n"
        "        int gp = 128;\n"
        "        IVector<Double> xv = Linalg.vector(xArr);\n"
        "        IVector<Double> yv = Linalg.vector(yArr);\n"
        "        double xBw = jointBandwidth(xv);\n"
        "        double yBw = jointBandwidth(yv);\n"
        "        IVector<Double> xGrid = Linalg.linspace(xv.minValue() - 3 * xBw, xv.maxValue() + 3 * xBw, gp);\n"
        "        IVector<Double> yGrid = Linalg.linspace(yv.minValue() - 3 * yBw, yv.maxValue() + 3 * yBw, gp);\n"
        "        extra.put(\"xKdeGrid\", xGrid.toDoubleArray());\n"
        "        extra.put(\"xKdeDens\", jointKdeDensity(xv, xGrid, xBw));\n"
        "        extra.put(\"yKdeGrid\", yGrid.toDoubleArray());\n"
        "        extra.put(\"yKdeDens\", jointKdeDensity(yv, yGrid, yBw));\n"
        "    }\n\n"
        "    private static double jointBandwidth(IVector<Double> data) {\n"
        "        double bw = 1.06 * data.stdValue() * Math.pow(data.length(), -0.2);\n"
        "        return bw > 0 && !Double.isNaN(bw) ? bw : 1;\n"
        "    }\n\n"
        "    private static double[] jointKdeDensity(IVector<Double> data, IVector<Double> xGrid, double bw) {\n"
        + wrapped_loop
        "    }\n\n"
    )

    kdeplot_start = text.find("    @Override public IPlot kdeplot")
    kdeplot_end = text.find("    @Override public IPlot subplots", kdeplot_start)
    kdeplot = text[kdeplot_start:kdeplot_end]
    kdeplot_new = kdeplot.replace(
        loop_block,
        "        double[] density = jointKdeDensity(data, xGrid, bw);\n",
    )
    text = text.replace(kdeplot, kdeplot_new, 1)

    anchor = '        holder.extraData.put("marginal", marginal != null ? marginal.name().toLowerCase() : "hist");\n        seriesList.clear();'
    repl = (
        '        holder.extraData.put("marginal", marginal != null ? marginal.name().toLowerCase() : "hist");\n'
        "        if (marginal == JointplotMarginal.KDE) {\n"
        "            putJointplotKde(holder.extraData, xArr, yArr);\n"
        "        }\n"
        "        seriesList.clear();"
    )
    text = text.replace(anchor, repl, 1)
    text = text.replace("    @Override public IPlot lineWithSecondaryY", helper + "    @Override public IPlot lineWithSecondaryY", 1)
    SP.write_text(text, encoding="utf-8")
    print("patched SvgPlot")


def patch_renderer():
    text = JR.read_text(encoding="utf-8")
    if "useKde" in text:
        print("renderer ok")
        return

    anchor = """        if (xData == null || yData == null) {
            svg.text(50, 50, "Jointplot requires x and y data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }

        double marginTop = config.paddingTop;"""
    insert = """        if (xData == null || yData == null) {
            svg.text(50, 50, "Jointplot requires x and y data")
               .textAnchor("middle").fill("#9ca3af").fontSize(13).done();
            return;
        }
        String marginal = series.extraData != null
            ? (String) series.extraData.getOrDefault("marginal", "hist") : "hist";
        boolean useKde = "kde".equalsIgnoreCase(marginal);
        double[] xKdeGrid = useKde ? (double[]) series.extraData.get("xKdeGrid") : null;
        double[] xKdeDens = useKde ? (double[]) series.extraData.get("xKdeDens") : null;
        double[] yKdeGrid = useKde ? (double[]) series.extraData.get("yKdeGrid") : null;
        double[] yKdeDens = useKde ? (double[]) series.extraData.get("yKdeDens") : null;

        double marginTop = config.paddingTop;"""
    text = text.replace(anchor, insert, 1)
    text = text.replace(
        "(yData[i] - yMinP) / yRangeP * (scatterH - 2 * pad)",
        "(yMaxP - yData[i]) / yRangeP * (scatterH - 2 * pad)",
        1,
    )

    hist_start = text.find("        // Draw marginal on bottom (histogram")
    hist_end = text.find("    }\n\n    private double min(double[] arr)")
    hist = text[hist_start:hist_end]
    draw = DRAW.read_text(encoding="utf-8")
    wrapped = (
        "        String jointColor = colorPalette[0];\n"
        "        if (useKde && xKdeGrid != null && xKdeDens != null && yKdeGrid != null && yKdeDens != null) {\n"
        + draw
        + "        } else {\n"
        + hist.replace("colorPalette[0]", "jointColor")
        + "        }\n"
    )
    text = text[:hist_start] + wrapped + text[hist_end:]
    JR.write_text(text, encoding="utf-8")
    print("patched renderer")


if __name__ == "__main__":
    loop = extract_kde_loop(SP.read_text(encoding="utf-8"))
    patch_svg_plot(loop)
    patch_renderer()
