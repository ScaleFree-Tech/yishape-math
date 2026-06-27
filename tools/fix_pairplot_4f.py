from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
old = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, xMin, xMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        for (int i = 0; i < n; i++) {\n"
    "            double px = plotLeft + pad + (sub.x.get(i) - xMin) / xRange * iw;\n"
    "            double py = plotBottom - pad - (sub.y.get(i) - yMin) / yRange * ih;\n"
    "            svg.circle(px, py, 2).fill(color).opacity(0.55).done();\n"
    "        }\n"
    "    }\n\n"
    "    @SuppressWarnings(\"unchecked\")\n"
)
new = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);\n"
    "        for (int i = 0; i < n; i++) {\n"
    "            double px = plotLeft + pad + (sub.x.get(i) - xMin) / xRange * iw;\n"
    "            double py = plotBottom - pad - (sub.y.get(i) - yMin) / yRange * ih;\n"
    "            svg.circle(px, py, 2).fill(color).opacity(0.55).done();\n"
    "        }\n"
    "    }\n\n"
    "    @SuppressWarnings(\"unchecked\")\n"
)
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("4f ok")
