from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgCartesianRenderer.java"
s = p.read_text(encoding="utf-8")
old = "            String color = palette[si % palette.length];\n"
new = "            String color = resolveSeriesColor(s, si);\n"
if old not in s:
    raise SystemExit("cartesian color anchor missing")
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("cartesian resolveSeriesColor ok")
