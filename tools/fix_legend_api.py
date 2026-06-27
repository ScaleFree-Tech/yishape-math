from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
s = p.read_text(encoding="utf-8")

old = (
    "    public IPlot legend(String position) {\n"
    "        this.legendPosition = LegendPositions.sanitize(position);\n"
    "        return this;\n"
    "    }\n"
)
new = (
    "    public IPlot legend(String position) {\n"
    "        this.legendPosition = LegendPositions.sanitize(position);\n"
    "        chartConfig.showLegend = true;\n"
    "        return this;\n"
    "    }\n"
)
if old not in s:
    raise SystemExit("legend(String) anchor missing")
s = s.replace(old, new, 1)

old2 = (
    "    public IPlot legend() {\n"
    "        return legend(LegendPositions.BEST);\n"
    "    }\n"
)
new2 = (
    "    public IPlot legend() {\n"
    "        chartConfig.showLegend = true;\n"
    "        return legend(LegendPositions.BEST);\n"
    "    }\n"
)
if old2 not in s:
    raise SystemExit("legend() anchor missing")
s = s.replace(old2, new2, 1)

p.write_text(s, encoding="utf-8")
print("legend api ok")
