from pathlib import Path

p = Path(__file__).resolve().parents[1] / "src/main/java/com/yishape/lab/math/plot/svg/renderers/AbstractSvgChartRenderer.java"
s = p.read_text(encoding="utf-8")

insert_before = (
    "    /**\n"
    "     * Render legend as inline SVG elements. Position is controlled by {@code config.legendPosition}.\n"
    "     */\n"
    "    protected void renderLegend(List<SeriesData> seriesList,\n"
)

helpers = (
    "    /** PlotStyle 构造器占位色；多序列时应用主题色板索引色（与 Cartesian 绘制一致）。 */\n"
    "    private static final String PLOT_STYLE_FACTORY_COLOR = \"#5470c6\";\n\n"
    "    protected String resolveSeriesColor(SeriesData s, int index) {\n"
    "        String paletteColor = colorPalette[index % colorPalette.length];\n"
    "        if (s.style == null) {\n"
    "            return paletteColor;\n"
    "        }\n"
    "        String c = s.style.getColor();\n"
    "        if (c == null || c.isEmpty() || PLOT_STYLE_FACTORY_COLOR.equalsIgnoreCase(c)) {\n"
    "            return paletteColor;\n"
    "        }\n"
    "        return c;\n"
    "    }\n\n"
    "    private static String legendLineDash(String lineStyle) {\n"
    "        if (lineStyle == null || lineStyle.isEmpty()) {\n"
    "            return null;\n"
    "        }\n"
    "        return switch (lineStyle.toLowerCase()) {\n"
    "            case \"dashed\", \"--\" -> \"5,5\";\n"
    "            case \"dotted\", \":\" -> \"2,3\";\n"
    "            case \"dashdot\", \"-.\" -> \"5,3,2,3\";\n"
    "            default -> null;\n"
    "        };\n"
    "    }\n\n"
    "    private void drawLegendSwatch(SeriesData s, String color, double lx, double yRow) {\n"
    "        String t = s.type != null ? s.type : \"line\";\n"
    "        double cy = yRow + 12;\n"
    "        switch (t) {\n"
    "            case \"scatter\", \"bubble\" -> {\n"
    "                double r = s.style != null && s.style.getMarkerSize() > 0\n"
    "                    ? Math.max(2.5, s.style.getMarkerSize() * 0.55) : 4;\n"
    "                svg.circle(lx + 7.5, cy, r / 2).fill(color).stroke(color).strokeWidth(1).done();\n"
    "            }\n"
    "            case \"area\" -> svg.rect(lx, yRow + 5, 15, 11).fill(color).opacity(0.45)\n"
    "                .stroke(color).strokeWidth(0.85).rx(3).done();\n"
    "            case \"ci_band\" -> svg.rect(lx, yRow + 5, 15, 11).fill(color).opacity(0.35)\n"
    "                .stroke(color).strokeWidth(0.85).rx(3).done();\n"
    "            case \"errorbar\" -> {\n"
    "                svg.line(lx + 7.5, yRow + 4, lx + 7.5, yRow + 18).stroke(color).strokeWidth(1.5).done();\n"
    "                svg.line(lx + 3, cy, lx + 12, cy).stroke(color).strokeWidth(1.5).done();\n"
    "            }\n"
    "            default -> {\n"
    "                double lw = s.style != null && s.style.getLineWidth() > 0\n"
    "                    ? Math.min(s.style.getLineWidth(), 2.6) : 1.75;\n"
    "                String dash = s.style != null ? legendLineDash(s.style.getLineStyle()) : null;\n"
    "                RereSvgBuilder.LineBuilder lb = svg.line(lx + 1.5, cy, lx + 13.5, cy)\n"
    "                    .stroke(color).strokeWidth(lw).strokeLinecap(\"round\");\n"
    "                if (dash != null) {\n"
    "                    lb.strokeDasharray(dash);\n"
    "                }\n"
    "                lb.done();\n"
    "            }\n"
    "        }\n"
    "    }\n\n"
)

if "resolveSeriesColor" not in s:
    if insert_before not in s:
        raise SystemExit("insert anchor missing")
    s = s.replace(insert_before, helpers + insert_before, 1)

old_loop = (
    "        for (int i = 0; i < n; i++) {\n"
    "            SeriesData s = seriesList.get(i);\n"
    "            String color = s.style != null && s.style.getColor() != null\n"
    "                ? s.style.getColor() : colorPalette[i % colorPalette.length];\n"
    "            double yRow = ly + i * itemH;\n"
    "            svg.rect(lx, yRow + 5, 14, 14).fill(color)\n"
    "               .stroke(axisColor).strokeWidth(0.8).rx(2).done();\n"
    "            String name = s.name != null ? s.name : \"Series \" + (i + 1);\n"
    "            svg.text(lx + 22, yRow + 14, name)\n"
    "               .cssClass(\"tick-label\").fontSize(11).done();\n"
    "        }\n"
)
new_loop = (
    "        for (int i = 0; i < n; i++) {\n"
    "            SeriesData s = seriesList.get(i);\n"
    "            String color = resolveSeriesColor(s, i);\n"
    "            double yRow = ly + i * itemH;\n"
    "            drawLegendSwatch(s, color, lx, yRow);\n"
    "            String name = s.name != null ? s.name : \"Series \" + (i + 1);\n"
    "            svg.text(lx + 22, yRow + 14, name)\n"
    "               .cssClass(\"tick-label\").fontSize(11).done();\n"
    "        }\n"
)
if old_loop not in s:
    raise SystemExit("legend loop anchor missing")
s = s.replace(old_loop, new_loop, 1)

p.write_text(s, encoding="utf-8")
print("legend color/swatch ok")
