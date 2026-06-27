#!/usr/bin/env python3
"""Jointplot: hist vs fine-grained area marginals (reads marginal flag)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JR = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgJointplotRenderer.java"
SUB = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"


def hist_block_to_area(block: str, axis: str) -> str:
    """Turn histogram rect loop into filled path loop."""
    b = block.replace("Math.min(20,", "Math.min(128,")
    if axis == "x":
        old = """        for (int b = 0; b < bins; b++) {
            double barHeight = (xMaxCount > 0) ? xCounts[b] / xMaxCount * margBarH : 0;
            double bx = scatterX + b * binW;
            double by = histBaselineY;
            svg.rect(bx, by, binW - 1, barHeight).fill(color).opacity(0.6).done();
        }"""
        new = """        StringBuilder xPath = new StringBuilder();
        xPath.append(String.format("M %.2f %.2f", scatterX, histBaselineY));
        for (int b = 0; b < bins; b++) {
            double barHeight = (xMaxCount > 0) ? xCounts[b] / xMaxCount * margBarH : 0;
            double bx = scatterX + b * binW + binW / 2;
            xPath.append(String.format(" L %.2f %.2f", bx, histBaselineY + barHeight));
        }
        xPath.append(String.format(" L %.2f %.2f Z", scatterX + scatterW, histBaselineY));
        svg.path(xPath.toString()).fill(color).fillOpacity(0.55).stroke(color).strokeWidth(1.2).done();"""
        return b.replace(old, new, 1)
    old = """        for (int b = 0; b < binsY; b++) {
            double barWidth = (yMaxCount > 0) ? yCounts[b] / yMaxCount * margBarW : 0;
            double bx = histBaselineX;
            double by = scatterY + scatterH - (b + 1) * binH;
            svg.rect(bx, by, barWidth, binH - 1).fill(color).opacity(0.6).done();
        }"""
    new = """        StringBuilder yPath = new StringBuilder();
        yPath.append(String.format("M %.2f %.2f", histBaselineX, scatterY + scatterH));
        for (int b = 0; b < binsY; b++) {
            double barWidth = (yMaxCount > 0) ? yCounts[b] / yMaxCount * margBarW : 0;
            double by = scatterY + scatterH - (b + 0.5) * binH;
            yPath.append(String.format(" L %.2f %.2f", histBaselineX + barWidth, by));
        }
        yPath.append(String.format(" L %.2f %.2f Z", histBaselineX, scatterY));
        svg.path(yPath.toString()).fill(color).fillOpacity(0.55).stroke(color).strokeWidth(1.2).done();"""
    return b.replace(old, new, 1)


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

        double marginTop = config.paddingTop;"""
    text = text.replace(anchor, insert, 1)
    text = text.replace(
        "(yData[i] - yMinP) / yRangeP * (scatterH - 2 * pad)",
        "(yMaxP - yData[i]) / yRangeP * (scatterH - 2 * pad)",
        1,
    )

    x_start = text.find("        // Draw marginal on bottom (histogram")
    y_start = text.find("        // Draw marginal on right (histogram")
    end = text.find("    }\n\n    private double min(double[] arr)")
    x_block = text[x_start:y_start]
    y_block = text[y_start:end]
    kde_x = hist_block_to_area(x_block, "x").replace("colorPalette[0]", "jointColor")
    kde_y = hist_block_to_area(y_block, "y").replace("colorPalette[0]", "jointColor")
    hist_x = x_block.replace("colorPalette[0]", "jointColor")
    hist_y = y_block.replace("colorPalette[0]", "jointColor")

    wrapped = (
        "        String jointColor = colorPalette[0];\n"
        "        if (useKde) {\n"
        + kde_x + kde_y
        + "        } else {\n"
        + hist_x + hist_y
        + "        }\n"
    )
    text = text[:x_start] + wrapped + text[end:]
    JR.write_text(text, encoding="utf-8")
    print("patched SvgJointplotRenderer")


if __name__ == "__main__":
    patch_renderer()
