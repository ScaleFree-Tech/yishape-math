from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
old = "            drawEmptyFacetCell(x, y, w, h);\n            return;\n        }\n        double plotLeft = x + PAIR_LEFT_TICK_BAND;"
new = "            drawEmptyFacetCell(x, y, w, h, row, col, rows, cols, xMin, xMax, 0, 1);\n            return;\n        }\n        double plotLeft = x + PAIR_LEFT_TICK_BAND;"
assert old in s
s = s.replace(old, new, 1)
old2 = "        double dataMin = data[0];\n        double dataMax = data[data.length - 1];"
new2 = "        double dataMin = xMin;\n        double dataMax = xMax;"
assert old2 in s
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8")
print("4a ok")
