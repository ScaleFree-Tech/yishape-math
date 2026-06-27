from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
old = (
    "    private void drawEmptyFacetCell(double x, double y, double w, double h) {\n"
    "        svg.rect(x, y, w, h).fill(\"none\").stroke(axisColor)\n"
    "           .strokeWidth(0.5).strokeDasharray(\"3,2\").done();\n"
    "    }"
)
new = (
    "    private void drawEmptyFacetCell(double x, double y, double w, double h,\n"
    "                                    int row, int col, int rows, int cols,\n"
    "                                    double xMin, double xMax, double yMin, double yMax) {\n"
    "        double plotLeft = x + PAIR_LEFT_TICK_BAND;\n"
    "        double plotRight = x + w - PAIR_RIGHT_PAD;\n"
    "        double plotTop = y + PAIR_TOP_PAD;\n"
    "        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;\n"
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        if (col == 0) {\n"
    "            drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        }\n"
    "        if (row == rows - 1) {\n"
    "            drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, xMin, xMax, 3);\n"
    "        }\n"
    "    }"
)
if old not in s:
    raise SystemExit("drawEmptyFacetCell block not found")
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("step1 ok")
