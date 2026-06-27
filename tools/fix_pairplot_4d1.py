from pathlib import Path
p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgSubplotsRenderer.java"
s = p.read_text(encoding="utf-8")
marker = "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n                                 double x, double y, double w, double h, String color) {\n"
if marker not in s:
    raise SystemExit("scatter sig missing")
s = s.replace(
    marker,
    "    private void drawMiniScatter(StringBuilder sb, SeriesData sub,\n"
    "                                 double x, double y, double w, double h, String color,\n"
    "                                 int row, int col, int rows, int cols,\n"
    "                                 double xMin, double xMax, double yMin, double yMax) {\n",
    1,
)
p.write_text(s, encoding="utf-8")
print("4d1 ok")
