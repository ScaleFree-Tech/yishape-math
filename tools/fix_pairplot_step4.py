from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")

hist_empty_old = "            drawEmptyFacetCell(x, y, w, h);\n            return;\n        }\n        double plotLeft = x + PAIR_LEFT_TICK_BAND;"
hist_empty_new = (
    "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, 0, 1);\n"
    "            return;\n"
    "        }\n"
    "        double plotLeft = x + PAIR_LEFT_TICK_BAND;"
)
if hist_empty_old not in s:
    raise SystemExit("hist empty call missing")
s = s.replace(hist_empty_old, hist_empty_new, 1)

hist_range_old = (
    "        java.util.Arrays.sort(data);\n"
    "        double dataMin = data[0];\n"
    "        double dataMax = data[data.length - 1];\n"
)
hist_range_new = (
    "        java.util.Arrays.sort(data);\n"
    "        double dataMin = xMin;\n"
    "        double dataMax = xMax;\n"
)
if hist_range_old not in s:
    raise SystemExit("hist range missing")
s = s.replace(hist_range_old, hist_range_new, 1)

hist_axis_old = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, dataMin, dataMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, 0, maxCount, 2);\n"
    "    }\n\n"
    "    private void drawMiniLine(StringBuilder sb, SeriesData sub,\n"
    "                              double x, double y, double w, double h, String color) {\n"
)
hist_axis_new = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, dataMin, dataMax, 0, maxCount, y, h);\n"
    "    }\n\n"
    "    private void drawMiniLine(StringBuilder sb, SeriesData sub,\n"
    "                              double x, double y, double w, double h, String color,\n"
    "                              int row, int col, int rows, int cols,\n"
    "                              double xMin, double xMax, double yMin, double yMax) {\n"
)
if hist_axis_old not in s:
    raise SystemExit("hist axis missing")
s = s.replace(hist_axis_old, hist_axis_new, 1)

line_sig_calls = [
    ("            drawEmptyFacetCell(x, y, w, h);\n            return;\n        }\n        int n = Math.min(sub.x.length(), sub.y.length());\n        if (n < 2) {\n            drawEmptyFacetCell(x, y, w, h);",
     "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);\n            return;\n        }\n        int n = Math.min(sub.x.length(), sub.y.length());\n        if (n < 2) {\n            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);"),
]
for a, b in line_sig_calls:
    if a not in s:
        raise SystemExit("line call block missing")
    s = s.replace(a, b, 1)

line_range_old = (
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
if line_range_old not in s:
    raise SystemExit("line range block missing")
s = s.replace(line_range_old, "        double xRange = xMax - xMin;\n", 1)

line_axis_old = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, xMin, xMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        svg.path(path.toString()).fill(\"none\").stroke(color).strokeWidth(1.5).done();\n"
    "    }\n\n"
    "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n"
    "                                 double x, double y, double w, double h, String color) {\n"
)
line_axis_new = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);\n"
    "        svg.path(path.toString()).fill(\"none\").stroke(color).strokeWidth(1.5).done();\n"
    "    }\n\n"
    "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n"
    "                                 double x, double y, double w, double h, String color,\n"
    "                                 int row, int col, int rows, int cols,\n"
    "                                 double xMin, double xMax, double yMin, double yMax) {\n"
)
if line_axis_old not in s:
    raise SystemExit("line axis block missing")
s = s.replace(line_axis_old, line_axis_new, 1)

scatter_calls_old = (
    "            drawEmptyFacetCell(x, y, w, h);\n            return;\n        }\n        int n = Math.min(sub.x.length(), sub.y.length());\n        if (n == 0) {\n            drawEmptyFacetCell(x, y, w, h);\n            return;\n        }\n"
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
)
scatter_calls_new = (
    "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);\n            return;\n        }\n        int n = Math.min(sub.x.length(), sub.y.length());\n        if (n == 0) {\n"
    "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, yMin, yMax);\n            return;\n        }\n"
)
if scatter_calls_old not in s:
    raise SystemExit("scatter calls block missing")
s = s.replace(scatter_calls_old, scatter_calls_new, 1)

scatter_axis_old = (
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, y + h - 2, xMin, xMax, 3);\n"
    "        drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        for (int i = 0; i < n; i++) {\n"
)
scatter_axis_new = (
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);\n"
    "        for (int i = 0; i < n; i++) {\n"
)
if scatter_axis_old not in s:
    raise SystemExit("scatter axis block missing")
s = s.replace(scatter_axis_old, scatter_axis_new, 1)

p.write_text(s, encoding="utf-8")
print("step4 ok")
