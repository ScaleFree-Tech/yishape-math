#!/usr/bin/env python3
"""Implement hue grouping for line/scatter and multi-group boxplot rendering."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patch_svg_plot_hue():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/SvgPlot.java"
    text = path.read_text(encoding="utf-8")
    if "assignHueGroupedCartesianSeries" in text:
        print("hue already patched")
        return
    old = """    @Override public IPlot line(IVector x, IVector y, List<String> hue) {
        return line(x, y);
    }
    @Override public IPlot line(IVector x, IVector y, List<String> hue, List<String> styleGroup) {
        return line(x, y);
    }"""
    new = """    @Override public IPlot line(IVector x, IVector y, List<String> hue) {
        return assignHueGroupedCartesianSeries(x, y, hue, "line");
    }
    @Override public IPlot line(IVector x, IVector y, List<String> hue, List<String> styleGroup) {
        return assignHueGroupedCartesianSeries(x, y, hue, "line");
    }"""
    if old not in text:
        raise SystemExit("line hue anchor missing")
    text = text.replace(old, new, 1)
    old2 = """    @Override public IPlot scatter(IVector x, IVector y, List<String> hue) {
        return scatter(x, y);
    }"""
    new2 = """    @Override public IPlot scatter(IVector x, IVector y, List<String> hue) {
        return assignHueGroupedCartesianSeries(x, y, hue, "scatter");
    }"""
    if old2 not in text:
        raise SystemExit("scatter hue anchor missing")
    text = text.replace(old2, new2, 1)
    helper = """
    private IPlot assignHueGroupedCartesianSeries(IVector x, IVector y, List<String> hue, String type) {
        if (hue == null || hue.isEmpty() || x == null || y == null) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        int n = Math.min(x.length(), Math.min(y.length(), hue.size()));
        if (n <= 0) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        java.util.LinkedHashMap<String, java.util.List<Integer>> buckets = new java.util.LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            String key = hue.get(i) != null ? hue.get(i) : ("G" + i);
            buckets.computeIfAbsent(key, k -> new java.util.ArrayList<>()).add(i);
        }
        if (buckets.size() <= 1) {
            return "line".equals(type) ? line(x, y) : scatter(x, y);
        }
        abandonFacet();
        currentChartType = ChartType.LINE;
        seriesList.clear();
        chartConfig.showLegend = true;
        for (java.util.Map.Entry<String, java.util.List<Integer>> e : buckets.entrySet()) {
            java.util.List<Integer> idx = e.getValue();
            double[] xs = new double[idx.size()];
            double[] ys = new double[idx.size()];
            for (int j = 0; j < idx.size(); j++) {
                int k = idx.get(j);
                xs[j] = ((Number) x.get(k)).doubleValue();
                ys[j] = ((Number) y.get(k)).doubleValue();
            }
            SeriesData s = new SeriesData(e.getKey(), Linalg.vector(xs), Linalg.vector(ys), new PlotStyle(), type);
            seriesList.add(s);
        }
        return this;
    }
"""
    anchor = "    private void applyPieLabels(List<String> labels) {"
    if anchor not in text:
        raise SystemExit("applyPieLabels anchor missing")
    text = text.replace(anchor, helper + "\n" + anchor, 1)
    path.write_text(text, encoding="utf-8")
    print("patched SvgPlot hue")


def patch_boxplot_groups():
    path = ROOT / "src/main/java/com/yishape/lab/math/plot/svg/renderers/SvgBoxplotRenderer.java"
    text = path.read_text(encoding="utf-8")
    if "renderGroupedBoxplots" in text:
        print("boxplot groups already patched")
        return
    old = """        if (series.y == null) return;
        IVector<Double> yData = series.y;

        // ── 数据预处理 ──────────────────────────────────────"""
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
                renderGroupedBoxplots(sb, groups, config, themeManager);
                return;
            }
        }

        // ── 数据预处理 ──────────────────────────────────────"""
    if old not in text:
        raise SystemExit("boxplot anchor missing")
    text = text.replace(old, new, 1)
    grouped_method = """
    private void renderGroupedBoxplots(StringBuilder sb,
            java.util.LinkedHashMap<String, java.util.List<Double>> groups,
            ChartConfig config, ThemeManager themeManager) {
        java.util.List<String> names = new java.util.ArrayList<>(groups.keySet());
        int g = names.size();
        double cLeft = config.paddingLeft;
        double cRight = config.width - config.paddingRight;
        double cBottom = config.height - config.paddingBottom;
        double chartWidth = cRight - cLeft;
        double slot = chartWidth / g;
        double boxWidth = Math.min(60, slot * 0.55);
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
        double pad = (globalMax - globalMin) * 0.12;
        if (pad <= 0) pad = 1;
        double displayMin = globalMin - pad;
        double displayMax = globalMax + pad;
        drawYAxisCartesianFrame(config, displayMin, displayMax);
        for (int gi = 0; gi < g; gi++) {
            double[] sorted = groupSorted.get(gi);
            double centerX = cLeft + slot * gi + slot / 2.0;
            drawSingleBoxplot(sorted, centerX, boxWidth, config, displayMin, displayMax, colorPalette[gi % colorPalette.length]);
            svg.text(centerX, config.height - config.paddingBottom + 34, names.get(gi))
               .textAnchor("middle").cssClass("tick-label").done();
        }
        appendAxisTitleLabels(config);
    }

    private void drawSingleBoxplot(double[] sorted, double centerX, double boxWidth,
            ChartConfig config, double displayMin, double displayMax, String primary) {
        double q1 = quantileLinear(sorted, 0.25);
        double median = quantileLinear(sorted, 0.50);
        double q3 = quantileLinear(sorted, 0.75);
        double iqr = q3 - q1;
        double dataMin = sorted[0];
        double dataMax = sorted[sorted.length - 1];
        double whiskerLo = Math.max(dataMin, q1 - 1.5 * iqr);
        double whiskerHi = Math.min(dataMax, q3 + 1.5 * iqr);
        double boxTopY = dataToY(config, q3, displayMin, displayMax);
        double boxBotY = dataToY(config, q1, displayMin, displayMax);
        double medianY = dataToY(config, median, displayMin, displayMax);
        double whiskerTopY = dataToY(config, whiskerHi, displayMin, displayMax);
        double whiskerBotY = dataToY(config, whiskerLo, displayMin, displayMax);
        String boxFill = primary;
        svg.g().stroke(primary).strokeWidth(1.5).fill("none").open();
        svg.line(centerX, whiskerTopY, centerX, boxTopY).done();
        svg.line(centerX, boxBotY, centerX, whiskerBotY).done();
        svg.gEnd();
        double capSpan = boxWidth * 0.32;
        svg.g().stroke(primary).strokeWidth(1.5).fill("none").open();
        svg.line(centerX - capSpan, whiskerTopY, centerX + capSpan, whiskerTopY).done();
        svg.line(centerX - capSpan, whiskerBotY, centerX + capSpan, whiskerBotY).done();
        svg.gEnd();
        svg.rect(centerX - boxWidth / 2, boxTopY, boxWidth, boxBotY - boxTopY)
           .fill(boxFill).fillOpacity(0.28).stroke(primary).strokeWidth(1.8).done();
        svg.line(centerX - boxWidth / 2, medianY, centerX + boxWidth / 2, medianY)
           .stroke(primary).strokeWidth(2).done();
    }

"""
    text = text.replace("    private String hexWithAlpha", grouped_method + "    private String hexWithAlpha", 1)
    path.write_text(text, encoding="utf-8")
    print("patched SvgBoxplotRenderer groups")


if __name__ == "__main__":
    patch_svg_plot_hue()
    patch_boxplot_groups()
