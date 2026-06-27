#!/usr/bin/env python3
"""Violin multi-group: extract existing draw block into renderViolinShape."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"
    text = path.read_text(encoding="utf-8")
    if "renderGroupedViolins" in text:
        print("already patched")
        return

    group_old = """        if (series.y == null) return;
        IVector<Double> yData = series.y;

        double[] sorted = new double[yData.length()];"""
    group_new = """        if (series.y == null) return;
        IVector<Double> yData = series.y;
        if (series.labels != null && series.labels.size() == yData.length()) {
            java.util.LinkedHashMap<String, java.util.List<Double>> groups = new java.util.LinkedHashMap<>();
            for (int i = 0; i < yData.length(); i++) {
                String lab = series.labels.get(i);
                groups.computeIfAbsent(lab != null ? lab : ("G" + i), k -> new java.util.ArrayList<>())
                    .add(yData.get(i));
            }
            if (groups.size() > 1) {
                renderGroupedViolins(groups, config);
                return;
            }
        }

        double[] sorted = new double[yData.length()];"""
    text = text.replace(group_old, group_new, 1)

    draw_start = text.find("        double min = sorted[0], max = sorted[sorted.length - 1];")
    chart_start = text.find("        double chartWidth = config.width - config.paddingLeft - config.paddingRight;", draw_start)
    append_start = text.find("        appendAxisTitleLabels(config);", draw_start)
    if draw_start < 0 or chart_start < 0 or append_start < 0:
        raise SystemExit("markers missing")

    stats_kde = text[draw_start:chart_start]
    layout_axis = text[chart_start:append_start]

    shape_body = stats_kde.replace("kdeMin", "yMin").replace("kdeMax", "yMax")
    shape_body = shape_body.replace("series.y.length()", "sorted.length")
    shape_body = shape_body.replace(
        "String violinFill = hexAlpha(colorPalette[0], 0.6);",
        "String violinFill = hexAlpha(strokeColor, 0.6);",
    )
    shape_body = shape_body.replace(
        ".stroke(colorPalette[0]).strokeWidth(1.5).done();",
        ".stroke(strokeColor).strokeWidth(1.5).done();",
    )

    single_path = stats_kde + layout_axis.replace(
        "        // Violin fill",
        "        renderViolinShape(sorted, centerX, maxViolinWidth, colorPalette[0], config, kdeMin, kdeMax);\n        // Violin fill",
    )
    viol_start = single_path.find("        // Violin fill")
    whisker_end = single_path.rfind(".stroke(textColor).strokeWidth(1).done();", viol_start)
    whisker_end = single_path.find("\n", whisker_end) + 1
    single_path = single_path[:viol_start] + single_path[whisker_end:]

    grouped = """
    private void renderGroupedViolins(java.util.LinkedHashMap<String, java.util.List<Double>> groups,
                                      ChartConfig config) {
        java.util.List<String> names = new java.util.ArrayList<>(groups.keySet());
        int g = names.size();
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double chartWidth = cRight - cLeft;
        double slot = chartWidth / g;
        double globalMin = Double.MAX_VALUE;
        double globalMax = -Double.MAX_VALUE;
        java.util.List<double[]> groupSorted = new java.util.ArrayList<>();
        for (String name : names) {
            java.util.List<Double> vals = groups.get(name);
            double[] sorted = new double[vals.size()];
            for (int i = 0; i < vals.size(); i++) sorted[i] = vals.get(i);
            java.util.Arrays.sort(sorted);
            groupSorted.add(sorted);
            globalMin = Math.min(globalMin, sorted[0]);
            globalMax = Math.max(globalMax, sorted[sorted.length - 1]);
        }
        double pad = (globalMax - globalMin) * 0.15;
        if (pad <= 0) pad = 1;
        double displayMin = globalMin - pad;
        double displayMax = globalMax + pad;
        drawYAxisCartesianFrame(config, displayMin, displayMax);
        double maxViolinWidth = Math.min(50, slot * 0.55);
        for (int gi = 0; gi < g; gi++) {
            double centerX = cLeft + slot * gi + slot / 2.0;
            renderViolinShape(groupSorted.get(gi), centerX, maxViolinWidth,
                colorPalette[gi % colorPalette.length], config, displayMin, displayMax);
            svg.text(centerX, config.height - config.paddingBottom + 34, names.get(gi))
               .textAnchor("middle").cssClass("tick-label").done();
        }
        appendAxisTitleLabels(config);
    }

    private void renderViolinShape(double[] sorted, double centerX, double maxViolinWidth,
                                   String strokeColor, ChartConfig config,
                                   double yMin, double yMax) {
"""
    shape_method = grouped + shape_body + "    }\n\n"

    sorted_end = text.find("        java.util.Arrays.sort(sorted);\n\n", text.find("double[] sorted"))
    sorted_end = text.find("\n\n", sorted_end) + 2 if sorted_end > 0 else draw_start
    prefix = text[:sorted_end]
    suffix = text[append_start:]
    new_text = prefix + single_path + suffix
    new_text = new_text.replace(
        "    private double calculateStd",
        shape_method + "    private double calculateStd",
        1,
    )
    path.write_text(new_text, encoding="utf-8")
    print("patched SvgViolinRenderer groups v2")


if __name__ == "__main__":
    main()
