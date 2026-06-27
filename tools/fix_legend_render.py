from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for rel in (
    "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgCartesianRenderer.java",
    "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgBarRenderer.java",
):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    old = (
        "        renderMultiSeries(sb, seriesList, config, themeManager);\n"
        "        buildFooter(sb);\n"
    )
    new = (
        "        renderMultiSeries(sb, seriesList, config, themeManager);\n"
        "        renderLegend(seriesList, config, themeManager);\n"
        "        buildFooter(sb);\n"
    )
    if old not in s:
        old2 = (
            "        renderMultiSeries(sb, dataList, config, themeManager);\n"
            "        buildFooter(sb);\n"
        )
        new2 = (
            "        renderMultiSeries(sb, dataList, config, themeManager);\n"
            "        renderLegend(dataList, config, themeManager);\n"
            "        buildFooter(sb);\n"
        )
        if old2 not in s:
            raise SystemExit(f"anchor missing in {rel}")
        s = s.replace(old2, new2, 1)
    else:
        s = s.replace(old, new, 1)
    p.write_text(s, encoding="utf-8")
    print("patched", rel)
