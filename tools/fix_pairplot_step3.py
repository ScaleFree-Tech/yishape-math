from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")

loop_old = (
    "            SeriesData sub = subplotSeries.get(idx);\n"
    "            String color = cellColor(sub, idx);\n"
    "            if (sub == null || \"empty\".equals(sub.type)) {\n"
    "                drawEmptyFacetCell(x, y, innerW, innerH);\n"
    "                continue;\n"
    "            }\n"
    "            String t = sub.type != null ? sub.type : \"scatter\";\n"
    "            if (\"histogram\".equals(t)) {\n"
    "                drawMiniHistogramFromY(sb, sub, x, y, innerW, innerH, color);\n"
    "            } else if (\"line\".equals(t)) {\n"
    "                drawMiniLine(sb, sub, x, y, innerW, innerH, color);\n"
    "            } else if (\"scatter\".equals(t)) {\n"
    "                drawMiniScatter(sb, sub, x, y, innerW, innerH, color);\n"
    "            } else {\n"
    "                drawEmptyFacetCell(x, y, innerW, innerH);\n"
    "            }\n"
)
loop_new = (
    "            SeriesData sub = subplotSeries.get(idx);\n"
    "            String color = cellColor(sub, idx);\n"
    "            double[] colMinArr = series.extraData != null\n"
    "                ? (double[]) series.extraData.get(\"pairplotColMin\") : null;\n"
    "            double[] colMaxArr = series.extraData != null\n"
    "                ? (double[]) series.extraData.get(\"pairplotColMax\") : null;\n"
    "            double colXMin = 0, colXMax = 1, rowYMin = 0, rowYMax = 1;\n"
    "            if (colMinArr != null && col < colMinArr.length) {\n"
    "                colXMin = colMinArr[col];\n"
    "                colXMax = colMaxArr[col];\n"
    "            }\n"
    "            if (colMinArr != null && row < colMinArr.length) {\n"
    "                rowYMin = colMinArr[row];\n"
    "                rowYMax = colMaxArr[row];\n"
    "            }\n"
    "            if (sub == null || \"empty\".equals(sub.type)) {\n"
    "                drawEmptyFacetCell(x, y, innerW, innerH, row, col, rows, cols,\n"
    "                    colXMin, colXMax, rowYMin, rowYMax);\n"
    "                continue;\n"
    "            }\n"
    "            String t = sub.type != null ? sub.type : \"scatter\";\n"
    "            if (\"histogram\".equals(t)) {\n"
    "                drawMiniHistogramFromY(sb, sub, x, y, innerW, innerH, color,\n"
    "                    row, col, rows, cols, colXMin, colXMax);\n"
    "            } else if (\"line\".equals(t)) {\n"
    "                drawMiniLine(sb, sub, x, y, innerW, innerH, color,\n"
    "                    row, col, rows, cols, colXMin, colXMax, rowYMin, rowYMax);\n"
    "            } else if (\"scatter\".equals(t)) {\n"
    "                drawMiniScatter(sb, sub, x, y, innerW, innerH, color,\n"
    "                    row, col, rows, cols, colXMin, colXMax, rowYMin, rowYMax);\n"
    "            } else {\n"
    "                drawEmptyFacetCell(x, y, innerW, innerH, row, col, rows, cols,\n"
    "                    colXMin, colXMax, rowYMin, rowYMax);\n"
    "            }\n"
)
if loop_old not in s:
    raise SystemExit("loop block missing")
s = s.replace(loop_old, loop_new, 1)

axis_helper = (
    "    private void drawPairplotAxisFrame(double plotLeft, double plotRight, double plotTop, double plotBottom,\n"
    "                                       int row, int col, int rows, int cols,\n"
    "                                       double xMin, double xMax, double yMin, double yMax,\n"
    "                                       double cellY, double cellH) {\n"
    "        svg.line(plotLeft, plotBottom, plotRight, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        svg.line(plotLeft, plotTop, plotLeft, plotBottom).stroke(axisColor).strokeWidth(0.5).done();\n"
    "        if (col == 0) {\n"
    "            drawLeftYTicksOnly(plotLeft, plotTop, plotBottom, yMin, yMax, 3);\n"
    "        }\n"
    "        if (row == rows - 1) {\n"
    "            drawInsetBottomXTicksInCell(plotLeft, plotRight, plotBottom, cellY + cellH - 2, xMin, xMax, 3);\n"
    "        }\n"
    "    }\n\n"
)
insert_before = "    private void drawEmptyFacetCell(double x, double y, double w, double h,\n"
if insert_before not in s:
    raise SystemExit("insert point missing")
if "drawPairplotAxisFrame" not in s:
    s = s.replace(insert_before, axis_helper + insert_before, 1)

empty_body_old = (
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
    "    }\n\n"
    "    private void drawMiniHistogramFromY(StringBuilder sb, SeriesData sub,\n"
    "                                        double x, double y, double w, double h, String color) {\n"
)
empty_body_new = (
    "        double plotLeft = x + PAIR_LEFT_TICK_BAND;\n"
    "        double plotRight = x + w - PAIR_RIGHT_PAD;\n"
    "        double plotTop = y + PAIR_TOP_PAD;\n"
    "        double plotBottom = y + h - PAIR_BOTTOM_TICK_BAND;\n"
    "        drawPairplotAxisFrame(plotLeft, plotRight, plotTop, plotBottom,\n"
    "            row, col, rows, cols, xMin, xMax, yMin, yMax, y, h);\n"
    "    }\n\n"
    "    private void drawMiniHistogramFromY(StringBuilder sb, SeriesData sub,\n"
    "                                        double x, double y, double w, double h, String color,\n"
    "                                        int row, int col, int rows, int cols,\n"
    "                                        double xMin, double xMax) {\n"
)
if empty_body_old not in s:
    raise SystemExit("empty body old missing")
s = s.replace(empty_body_old, empty_body_new, 1)

p.write_text(s, encoding="utf-8")
print("step3 ok")
