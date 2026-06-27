from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
old = (
    "        if (sub.x == null || sub.y == null) {\n"
    "            drawEmptyFacetCell(x, y, w, h);\n"
    "            return;\n"
    "        }\n"
    "        int n = Math.min(sub.x.length(), sub.y.length());\n"
    "        if (n < 2) {\n"
    "            drawEmptyFacetCell(x, y, w, h);\n"
    "            return;\n"
    "        }\n"
    "        double xMin = Double.MAX_VALUE, xMax = -Double.MAX_VALUE;\n"
    "        double yMin = Double.MAX_VALUE, yMax = -Double.MAX_VALUE;\n"
    "        for (int i = 0; i < n; i++) {\n"
    "            double xv = sub.x.get(i);\n"
    "            double yv = sub.y.get(i);\n"
    "            xMin = Math.min(xMin, xv);\n"
    "            xMax = Math.max(xMax, xv);\n"
    "            yMin = Math.min(yMin, yv);\n"
    "            yMax = Math.max(yMax, yv);\n"
    "        }\n"
    "        double xRange = xMax - xMin;\n"
)
new = (
    "        if (sub.x == null || sub.y == null) {\n"
    "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);\n"
    "            return;\n"
    "        }\n"
    "        int n = Math.min(sub.x.length(), sub.y.length());\n"
    "        if (n < 2) {\n"
    "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);\n"
    "            return;\n"
    "        }\n"
    "        double xRange = xMax - xMin;\n"
)
assert old in s
s = s.replace(old, new, 1)
old2 = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, xMin, xMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        svg.path(path.toString()).fill(\"none\").stroke(color).strokeWidth(1.5).done();\n"
    "    }\n\n"
    "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n"
    "                                 double x, double y, double w, double h, String color) {\n"
)
new2 = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);\n"
    "        svg.path(path.toString()).fill(\"none\").stroke(color).strokeWidth(1.5).done();\n"
    "    }\n\n"
    "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n"
    "                                 double x, double y, double w, double h, String color,\n"
    "                                 int row, int col, int rows, int cols,\n"
    "                                 double xMin, double xMax, double yMin, double yMax) {\n"
)
assert old2 in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8")
print("4c ok")
