#!/usr/bin/env python3
"""Jointplot marginal: read marginal flag; KDE via relocated patterns."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgJointplotRenderer.java"


def main():
    text = path.read_text(encoding="utf-8")
    if "drawMarginalKdeX" in text:
        print("already patched")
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

        double marginTop = config.paddingTop;"""
    if anchor not in text:
        raise SystemExit("anchor missing")
    text = text.replace(anchor, insert, 1)

    hist_start = text.find("        // Draw marginal on bottom (histogram")
    hist_end = text.find("    }\n\n    private double min(double[] arr)")
    if hist_start < 0 or hist_end < 0:
        raise SystemExit("hist block missing")
    hist_block = text[hist_start:hist_end]

    hist_wrapped = """        String color = colorPalette[0];
        if (useKde) {
            drawMarginalKdeX(xData, scatterX, scatterY, scatterW, scatterH, marginalSize,
                xMinP, xMaxP, xRangeP, pad, color);
            drawMarginalKdeY(yData, scatterX, scatterY, scatterW, scatterH, marginalSize,
                yMinP, yMaxP, yRangeP, pad, color);
        } else {
""" + hist_block.replace("colorPalette[0]", "color") + """
        }
"""
    text = text[:hist_start] + hist_wrapped + text[hist_end:]

    # Fix scatter y-axis (SVG y grows downward)
    text = text.replace(
        "(yData[i] - yMinP) / yRangeP * (scatterH - 2 * pad)",
        "(yMaxP - yData[i]) / yRangeP * (scatterH - 2 * pad)",
        1,
    )

    kde_methods = Path(ROOT / "tools/jointplot_kde_methods.fragment").read_text(encoding="utf-8")
    text = text.replace(
        "    private double min(double[] arr) {",
        kde_methods + "\n    private double min(double[] arr) {",
        1,
    )
    path.write_text(text, encoding="utf-8")
    print("patched SvgJointplotRenderer")


if __name__ == "__main__":
    main()
