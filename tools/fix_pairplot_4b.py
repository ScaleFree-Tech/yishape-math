from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
old = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, dataMin, dataMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, 0, maxCount, 2);\n"
    "    }\n\n"
    "    private void drawMiniLine(StringBuilder sb, SeriesData sub,\n"
    "                              double x, double y, double w, double h, String color) {\n"
)
new = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, dataMin, dataMax, 0, maxCount, y, h);\n"
    "    }\n\n"
    "    private void drawMiniLine(StringBuilder sb, SeriesData sub,\n"
    "                              double x, double y, double w, double h, String color,\n"
    "                              int row, int col, int rows, int cols,\n"
    "                              double xMin, double xMax, double yMin, double yMax) {\n"
)
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("4b ok")
