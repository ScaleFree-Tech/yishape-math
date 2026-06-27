#!/usr/bin/env python3
"""Fix SvgViolinRenderer by relocating existing substrings only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"


def main():
    t = path.read_text(encoding="utf-8")
    bad_call = "renderViolinShape(sorted, centerX, maxViolinWidth, violinColor, config, kdeMin, kdeMax);"
    good_call = "renderViolinShape(sorted, centerX, maxViolinWidth, colorPalette[0], config, kdeMin, kdeMax);"
    if bad_call in t:
        t = t.replace(bad_call, good_call, 1)

    shape_pos = t.find("    private void renderViolinShape(")
    fill_pos = t.find("        // Violin fill", shape_pos)
    std_pos = t.find("    private double calculateStd", shape_pos)
    if shape_pos < 0 or fill_pos < 0 or std_pos < 0:
        raise SystemExit("structure markers missing")

    fill = t[fill_pos:std_pos].rstrip()
    if "String violinColor = colorPalette[0];" in fill:
        fill = fill.replace("        String violinColor = colorPalette[0];\n", "", 1)

    stats_pos = t.find("        double min = sorted[0], max = sorted[sorted.length - 1];")
    chart_pos = t.find("        double chartWidth = config.width - config.paddingLeft - config.paddingRight;", stats_pos)
    if stats_pos < 0 or chart_pos < 0:
        raise SystemExit("stats block missing")

    stats_kde = t[stats_pos:chart_pos]
    stats_for_shape = stats_kde.replace("kdeMin", "displayMin").replace("kdeMax", "displayMax")
    stats_for_shape = stats_for_shape.replace("series.y.length()", "sorted.length")

    inline_fill = fill.replace("displayMin", "kdeMin").replace("displayMax", "kdeMax")
    if good_call in t:
        t = t.replace(good_call, inline_fill, 1)

    brace = t.find("{", shape_pos) + 1
    header = t[shape_pos:brace]
    guard = "\n        if (maxKde <= 0) maxKde = 1;\n\n"
    new_shape = header + stats_for_shape + guard + fill + "\n    }\n\n"
    t = t[:shape_pos] + new_shape + t[std_pos:]

    if "if (maxKde <= 0) maxKde = 1;" not in t[shape_pos:std_pos]:
        pass

    path.write_text(t, encoding="utf-8")
    print("fixed SvgViolinRenderer.java")


if __name__ == "__main__":
    main()
