from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
s = p.read_text(encoding="utf-8")

old = (
    "    private void assignPrimaryOrFacet(SeriesData s, ChartType chartType) {\n"
    "        currentChartType = chartType;\n"
    "        if (facetMode && facetCells != null && facetCursor >= 0 && facetCursor < facetCells.length) {\n"
    "            facetCells[facetCursor] = s;\n"
    "            return;\n"
    "        }\n"
    "        seriesList.clear();\n"
    "        seriesList.add(s);\n"
    "    }\n"
)
new = (
    "    private void assignPrimaryOrFacet(SeriesData s, ChartType chartType) {\n"
    "        currentChartType = chartType;\n"
    "        if (facetMode && facetCells != null && facetCursor >= 0 && facetCursor < facetCells.length) {\n"
    "            facetCells[facetCursor] = s;\n"
    "            return;\n"
    "        }\n"
    "        if (!seriesList.isEmpty() && !sameRendererGroup(seriesList.get(0).type, s.type)) {\n"
    "            seriesList.clear();\n"
    "        }\n"
    "        seriesList.add(s);\n"
    "    }\n\n"
    "    /** 同渲染器组可叠加多序列（与 JavaFx {@code addSeries} 一致，供 legend / 多线叠加）。 */\n"
    "    private static boolean sameRendererGroup(String existing, String incoming) {\n"
    "        return rendererGroupKey(existing).equals(rendererGroupKey(incoming));\n"
    "    }\n\n"
    "    private static String rendererGroupKey(String type) {\n"
    "        if (type == null) {\n"
    "            return \"\";\n"
    "        }\n"
    "        return switch (type) {\n"
    "            case \"line\", \"scatter\", \"area\", \"step\", \"bubble\", \"errorbar\", \"ci_band\" -> \"cartesian\";\n"
    "            case \"bar\" -> \"bar\";\n"
    "            default -> type;\n"
    "        };\n"
    "    }\n"
)
if old not in s:
    raise SystemExit("assignPrimaryOrFacet anchor missing")
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("multi-series ok")
