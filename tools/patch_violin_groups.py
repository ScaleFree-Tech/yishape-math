#!/usr/bin/env python3
"""Violin multi-group rendering (mirrors SvgBoxplotRenderer grouping)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_violin_groups():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgViolinRenderer.java"
    text = path.read_text(encoding="utf-8")
    if "renderGroupedViolins" in text:
        print("SvgViolinRenderer already patched")
        return
    old = """        if (series.y == null) return;
        IVector<Double> yData = series.y;

        double[] sorted = new double[yData.length()];"""
    new = """        if (series.y == null) return;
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
    if old not in text:
        raise SystemExit("violin anchor missing")
    text = text.replace(old, new, 1)

    # Reuse existing single-violin body via extracted helper (move, not duplicate loops)
    marker = "        // Violin fill"
    idx = text.find(marker)
    if idx < 0:
        raise SystemExit("violin fill marker missing")
    end_marker = "        appendAxisTitleLabels(config);\n    }"
    end_idx = text.find(end_marker, idx)
    if end_idx < 0:
        raise SystemExit("violin end marker missing")
    body = text[idx:end_idx]

    grouped_header = """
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
                                   String violinColor, ChartConfig config,
                                   double displayMin, double displayMax) {
"""
    grouped_footer = """
    }

"""
    # Replace centerX/chart vars in body for grouped helper
    grouped_body = body.replace(
        "double centerX = config.paddingLeft + chartWidth / 2;",
        "",
    ).replace(
        "double maxViolinWidth = Math.min(50, chartWidth / 8);",
        "",
    ).replace(
        "drawYAxisCartesianFrame(config, kdeMin, kdeMax);",
        "",
    ).replace("kdeMin", "displayMin").replace("kdeMax", "displayMax")

    text = text[:idx] + "        renderViolinShape(sorted, centerX, maxViolinWidth, violinColor, config, kdeMin, kdeMax);\n" + text[end_idx:]

    text = text.replace(
        "    private double calculateStd",
        grouped_header + grouped_body + grouped_footer + "    private double calculateStd",
        1,
    )
    path.write_text(text, encoding="utf-8")
    print("patched SvgViolinRenderer groups")


if __name__ == "__main__":
    patch_violin_groups()
